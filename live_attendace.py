import os
import cv2
import time
import json
import shutil
import threading
import queue
import signal
from datetime import datetime, timedelta
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
import requests
from pinecone import Pinecone, ServerlessSpec

from ultralytics import YOLO
from sort.sort import Sort
from net_blaze import Blaze
from config import cfg_blaze
from core.model2 import ShuffleFaceNet
from sentence_transformers import SentenceTransformer

import litellm
litellm.drop_params = True
litellm.suppress_debug_info = True
_original_completion = litellm.completion
def _patched_completion(*args, **kwargs):
    if "messages" in kwargs:
        for msg in kwargs["messages"]:
            msg.pop("cache_breakpoint", None)
    return _original_completion(*args, **kwargs)
litellm.completion = _patched_completion
from crewai import Agent, Task, Crew, Process, LLM

os.environ["MISTRAL_API_KEY"]="" #paste your key here
PINECONE_API_KEY=""   #paste your key here

FACE_INDEX_NAME="face-embeddings"
SUMMARY_INDEX_NAME="summaries"
FACE_EMBEDDING_DIM=128
SUMMARY_EMBEDDING_DIM=384

PERSONS_DIR=os.path.join("persons", "camera_Webcam")
FACES_DIR=os.path.join("faces",   "camera_Webcam")
QUERY_FILE="query.txt"
ANSWER_FILE="answer.txt"
RELOAD_SENTINEL="reload_embeddings.flag"

TRACK_EXPIRY_SECONDS=5
FACE_SIM_THRESHOLD=0.60
BLAZE_INPUT_SIZE= 320
SHUFFLEFACENET_INPUT=(112, 112)
UNKNOWN_TTL_HOURS=24

DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_lock=threading.Lock()
embeddings_lock=threading.Lock()

for d in [PERSONS_DIR, FACES_DIR]:
    os.makedirs(d, exist_ok=True)

exit_queue=queue.Queue()

def check_keys(model, pretrained_state_dict):
    used=set(model.state_dict().keys()) & set(pretrained_state_dict.keys())
    assert len(used) > 0, "load NONE from pretrained checkpoint"
    return True

def remove_prefix(state_dict, prefix):
    f=lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
    return {f(k): v for k, v in state_dict.items()}

def load_model(model, pretrained_path, load_to_cpu):
    print(f"Loading pretrained model from {pretrained_path}")
    if load_to_cpu:
        d=torch.load(pretrained_path, map_location=lambda s, l: s)
    else:
        dev=torch.cuda.current_device()
        d=torch.load(pretrained_path, map_location=lambda s, l: s.cuda(dev))
    d=remove_prefix(d["state_dict"] if "state_dict" in d else d, "module.")
    check_keys(model,d)
    model.load_state_dict(d, strict=False)
    return model

print("Loading shared vision models")

yolo_model=YOLO("yolo11n.pt")

face_net=Blaze(cfg=cfg_blaze, phase="test").to(DEVICE)
face_net=load_model(face_net, "Blaze_Final_320.pth", load_to_cpu=(DEVICE.type=="cpu"))
face_net.eval()

net = ShuffleFaceNet().to(DEVICE)
ckpt = torch.load("best_1.ckpt", map_location=DEVICE)
net.load_state_dict(ckpt["net_state_dict"])
net.eval()

print("Connecting to Pinecone")
pc = Pinecone(api_key=PINECONE_API_KEY)

def _ensure_index(name: str, dim: int):
    existing = [idx.name for idx in pc.list_indexes()]
    if name not in existing:
        print(f"Creating pinecode index '{name}' (dim={dim})")
        pc.create_index(
            name=name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1") #you can use other clouds and use region nearest to you
        )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)
        print(f"Index '{name}' ready.")
    return pc.Index(name)

face_index=_ensure_index(FACE_INDEX_NAME,    FACE_EMBEDDING_DIM)
summary_index=_ensure_index(SUMMARY_INDEX_NAME, SUMMARY_EMBEDDING_DIM)

text_embedder=SentenceTransformer("all-MiniLM-L6-v2")

embeddings=torch.empty((0, FACE_EMBEDDING_DIM)).to(DEVICE)
class_names=[]

def load_embeddings_from_db():
    global embeddings, class_names

    try:
        stats=face_index.describe_index_stats()
        total_count=stats.total_vector_count
        if total_count==0:
            with embeddings_lock:
                embeddings=torch.empty((0, FACE_EMBEDDING_DIM)).to(DEVICE)
                class_names=[]
            print("No registrations yet")
            return
        
        top_k=min(total_count, 10000)
        zero_vec=[0.0]*FACE_EMBEDDING_DIM
        res=face_index.query(
            vector=zero_vec,
            top_k=top_k,
            include_values=True,
            include_metadata=True
        )
        #print(res)
        all_embs=[]
        all_names=[]
        for match in res.matches:
            if match.values:
                all_embs.append(match.values)
                all_names.append(match.metadata.get("person_name","unknown"))
        if all_embs:
            with embeddings_lock:
                embeddings=torch.tensor(all_embs,dtype=torch.float32).to(DEVICE)
                class_names=all_names
            print(f"Loaded {len(class_names)} face embeddings from Pinecone")
        else:
            with embeddings_lock:
                embeddings=torch.empty((0, FACE_EMBEDDING_DIM)).to(DEVICE)
                class_names = []
            print("No registrations yet")
    except Exception as e:
        print(f"[EmbLoad ERROR] {e}")

load_embeddings_from_db()

def db_reload_watcher():
    while True:
        try:
            if os.path.exists(RELOAD_SENTINEL):
                os.remove(RELOAD_SENTINEL)
                print("New registrations made")
                load_embeddings_from_db()
        except Exception:
            pass
        time.sleep(2)

def mistral_call(system:str,user:str,timeout:int=20)->str:
    url="https://api.mistral.ai/v1/chat/completions"
    headers={
        "Content-Type":"application/json",
        "Authorization":f"Bearer {os.environ['MISTRAL_API_KEY']}"
    }
    payload={
        "model": "mistral-small-latest",
        "messages": [
            {"role":"system","content":system},
            {"role":"user","content":user}
        ]
    }
    try:
        r = requests.post(url,json=payload,headers=headers,timeout=timeout)
        #print(r.status_code)
        if r.status_code==200:
            return r.json()["choices"][0]["message"]["content"].strip()
        print(f"[Mistral HTTP {r.status_code}] {r.text[:200]}")
    except Exception as e:
        print(f"[Mistral ERROR] {e}")
    return user

CREWAI_AVAILABLE=False
try:
    mistral_llm=LLM(
        model="mistral/mistral-small-latest",
        api_key=os.environ["MISTRAL_API_KEY"]
    )
    query_resolver_agent=Agent(
        role="Database Intelligence Query Responder",
        goal="Answer user questions strictly using provided records.Never fabricate. Never hallucinate",
        backstory="An expert analytical agent for surveillance attendance records.",
        verbose=False, 
        llm=mistral_llm
    )
    CREWAI_AVAILABLE = True
except Exception as e:
    print(f"[CrewAI init skipped] {e}")

def extract_embedding(img_crop:np.ndarray):
    if img_crop is None or img_crop.shape[0]<8 or img_crop.shape[1]<8:
        return None
    img=cv2.cvtColor(img_crop, cv2.COLOR_BGR2RGB)
    img=cv2.resize(img,SHUFFLEFACENET_INPUT,interpolation=cv2.INTER_LINEAR)
    img=(img.astype(np.float32)-127.5)/128.0
    img=img.transpose(2, 0, 1)
    t=torch.from_numpy(img).float().unsqueeze(0).to(DEVICE)
    with gpu_lock, torch.no_grad():
        emb=net(t)
    return emb.squeeze(0)


def detect_faces_in_image(img_bgr):
    if img_bgr is None or img_bgr.size==0:
        return []
    orig_h, orig_w=img_bgr.shape[:2]
    if orig_h<16 or orig_w<16:
        return []

    im_size_max=max(orig_h, orig_w)
    scale=BLAZE_INPUT_SIZE/im_size_max
    new_w= min(int(orig_w*scale),BLAZE_INPUT_SIZE)
    new_h=min(int(orig_h*scale),BLAZE_INPUT_SIZE)

    resized=cv2.resize(img_bgr,(new_w, new_h)).astype(np.float32)
    canvas=np.zeros((BLAZE_INPUT_SIZE, BLAZE_INPUT_SIZE, 3), dtype=np.float32)
    canvas[:new_h, :new_w]=resized
    #print(canvas)
    with gpu_lock:
        dets=face_net.predict_on_image(canvas, DEVICE)
    if dets is None or len(dets)==0:
        return []
    areas=(dets[:,2]-dets[:,0])*(dets[:,3]-dets[:,1])
    det=dets[int(np.argmax(areas))]
    if det[4]<0.18:
        return []

    x1=max(0,int(det[0]*im_size_max))
    y1=max(0,int(det[1]*im_size_max))
    x2=min(orig_w,int(det[2]*im_size_max))
    y2=min(orig_h,int(det[3]*im_size_max))
    if x2<=x1 or y2<=y1:
        return []
    #cv2.imread("crop.jpg",img_bgr[y1:y2,x1:x2])
    y2=min(orig_h,int(1.2*y2-0.8*y1))
    crop=img_bgr[y1:y2, x1:x2].copy()
    if crop.shape[0]<16 or crop.shape[1]<16:
        return []
    return [crop]

def store_summary_in_db(identity,summary,start_time,end_time,camera):
    vector_text=f"{identity} at {camera}: {summary}"
    vector=text_embedder.encode(vector_text).tolist()
    doc_id=f"{camera}_{identity}_{int(time.time())}"
    meta={
        "name":        identity,
        "summary":     summary,
        "start_time":  start_time,
        "end_time":    end_time,
        "camera_id":   camera,
        "camera_name": camera,
    }
    try:
        summary_index.upsert(vectors=[{
            "id":doc_id,
            "values":vector,
            "metadata":meta
        }])
    except Exception as e:
        print(f"[DB ERROR] {e}")

def cleanup_old_unknown_folders():
    while True:
        try:
            cutoff=datetime.now()-timedelta(hours=UNKNOWN_TTL_HOURS)
            for base_dir in [PERSONS_DIR,FACES_DIR]:
                if not os.path.exists(base_dir):
                    continue
                for folder_name in os.listdir(base_dir):
                    folder_path=os.path.join(base_dir, folder_name)
                    if not os.path.isdir(folder_path):
                        continue
                    mtime=datetime.fromtimestamp(os.path.getmtime(folder_path))
                    if mtime<cutoff:
                        shutil.rmtree(folder_path, ignore_errors=True)
                        print(f"Deleted expired folder:{folder_path}")
        except Exception as e:
            print(f"[Cleanup ERROR] {e}")
        time.sleep(3600)

def track_exit_processor_worker():
    while True:
        try:
            task=exit_queue.get()
            if task is None:
                break

            track_id,person_dir,face_dir,start_time,end_time=task
            if not os.path.exists(person_dir):
                exit_queue.task_done()
                continue

            person_files = sorted([
                os.path.join(person_dir,f)
                for f in os.listdir(person_dir)
                if f.lower().endswith((".jpg",".jpeg",".png"))
            ])
            if not person_files:
                exit_queue.task_done()
                continue

            os.makedirs(face_dir,exist_ok=True)
            face_crops_saved=[]

            for p_file in person_files:
                try:
                    p_img=cv2.imread(p_file)
                    crops=detect_faces_in_image(p_img)
                    if crops:
                        crop=crops[0]
                        f_path=os.path.join(face_dir, f"face_{os.path.basename(p_file)}")
                        cv2.imwrite(f_path, crop)
                        face_crops_saved.append(crop)
                except Exception as exc:
                    print(f"BlazeFace {os.path.basename(p_file)}: {exc}")

            if len(face_crops_saved) <1:
                print(
                    f"[Track {track_id}] BlazeFace found no faces in {len(person_files)} crops."
                )
                for p_file in person_files:
                    try:
                        p_img=cv2.imread(p_file)
                        if p_img is not None and p_img.shape[0]>=8 and p_img.shape[1]>=8:
                            face_crops_saved.append(p_img)
                    except Exception as exc:
                        print(f"[Fallback crop] {os.path.basename(p_file)}: {exc}")

            face_preds = []
            for crop in face_crops_saved:
                emb=extract_embedding(crop)
                if emb is None:
                    continue
                with embeddings_lock:
                    if embeddings.shape[0]>0:
                        sims=F.cosine_similarity(emb.unsqueeze(0),embeddings,dim=1)
                        top_idx=int(torch.argmax(sims).item())
                        top_sim=float(sims[top_idx].item())
                        print(f"Track {track_id} best:{class_names[top_idx]}  sim:{top_sim:.4f}")
                        if top_sim>=FACE_SIM_THRESHOLD:
                            face_preds.append(class_names[top_idx])
                        else:
                            face_preds.append("unknown")
                    else:
                        face_preds.append("unknown")

            identity="unknown"
            is_unknown=True
            if face_preds:
                identity=Counter(face_preds).most_common(1)[0][0]
                is_unknown=(identity=="unknown")

            if is_unknown:
                identity=f"unknown_{track_id}"

            today=datetime.now().strftime("%Y-%m-%d")
            n_frames=len(person_files)
            summary=mistral_call(
                system=(
                    "You are a surveillance logging assistant. "
                    "Write exactly one concise sentence. No preamble."
                ),
                user=(
                    f"Write a one-sentence surveillance log for '{identity}' "
                    f"detected at Webcam on {today}. "
                    f"Entered:{start_time}. Exited:{end_time}. "
                    f"Captured {n_frames} frames."
                )
            )
            print(f"TRACK {track_id}:{identity}")
            print(f"  Entered:{start_time}")
            print(f"  Exited:{end_time}")
            print(f"  Summary:{summary}")

            store_summary_in_db(identity,summary,start_time,end_time)

            if not is_unknown:
                shutil.rmtree(person_dir,ignore_errors=True)
                shutil.rmtree(face_dir,ignore_errors=True)
            else:
                print(f"Track {track_id}: Unknown person images retained:")
                print(f"  persons:{person_dir}")
                print(f"  faces:{face_dir}")
                print(f"  To register:python3 register_person.py --track_id {track_id}\n")

            exit_queue.task_done()

        except Exception as e:
            print(f"Error in exit loop: {e}")
            try:
                exit_queue.task_done()
            except Exception:
                pass

def query_loop():
    last_query = ""
    while True:
        try:
            if os.path.exists(QUERY_FILE):
                with open(QUERY_FILE, "r") as f:
                    query=f.read().strip()

                if query and query!=last_query:
                    print(f"\nQueryAgent Evaluating:'{query}'")

                    dummy_vec=[0.0]*SUMMARY_EMBEDDING_DIM
                    res=summary_index.query(
                        vector=dummy_vec,
                        top_k=1000,
                        include_metadata=True
                    )
                    metas=[m.metadata for m in res.matches]
                    context=json.dumps(metas, indent=2) if metas else "[]"

                    system_prompt=(
                        "You are an intelligent assistant for a surveillance attendance system. "
                        "You have access to attendance records from the database.\n\n"
                        "Rules:\n"
                        "1. If the question is about attendance, persons detected, entry/exit times, "
                        "or anything that should be in the records — answer ONLY from the provided records. "
                        "If the information is not in the records, say 'No matching records found.'\n"
                        "2. If the question is a general knowledge question (e.g. current date/time, "
                        "general facts, greetings, calculations) that does NOT require attendance data — "
                        "answer it directly from your own knowledge. "
                        "Do NOT say 'No matching records found' for general questions.\n"
                        "3. Always be concise and factual."
                    )
                    user_prompt=(
                        f"Question:{query}\n\n"
                        f"Attendance Records:\n{context}"
                    )

                    answer=""
                    #print(CREWAI_AVAILABLE)
                    if CREWAI_AVAILABLE:
                        try:
                            q_task=Task(
                                description=user_prompt,
                                expected_output="A clean factual answer.",
                                agent=query_resolver_agent
                            )
                            crew=Crew(
                                agents=[query_resolver_agent],
                                tasks=[q_task],
                                process=Process.sequential
                            )
                            answer=str(crew.kickoff()).strip()
                        except Exception as ce:
                            print(f"CrewAI query fallback: {ce}")

                    if not answer:
                        answer=mistral_call(system_prompt, user_prompt)

                    with open(ANSWER_FILE,"w")as f:
                        f.write(answer)
                    print(f"QueryAgent Answer:\n  {answer}\n")
                    last_query = query

        except Exception as e:
            print(f"[Query Error]: {e}")
        time.sleep(4)

def process_webcam_stream():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam")
        return

    tracker          = Sort(max_age=15, min_hits=3, iou_threshold=0.1)
    track_timestamps = {}
    track_last_seen  = {}
    finalized_tracks = set()

    print("Live Recognition pipeline started")

    while True:
        ret,frame=cap.read()
        if not ret:
            break

        now_dt=datetime.now()
        current_time=now_dt.strftime("%Y-%m-%d %H:%M:%S")

        results=yolo_model(frame,classes=[0],verbose=False,conf=0.5)[0]
        person_boxes=[
            [int(b[0]),int(b[1]),int(b[2]),int(b[3]),float(box.conf)]
            for box in results.boxes
            for b in [box.xyxy[0]]
        ]

        det_arr=np.array(person_boxes) if person_boxes else np.empty((0, 5))
        tracks=tracker.update(det_arr)

        for track in tracks:
            x1,y1,x2,y2,tid_f=track
            tid=int(tid_f)

            if tid in finalized_tracks:
                continue

            if tid not in track_timestamps:
                track_timestamps[tid]=(current_time, current_time)
                print(f"New person -> Track {tid} at {current_time}")
            else:
                track_timestamps[tid]=(track_timestamps[tid][0],current_time)

            track_last_seen[tid]=now_dt

            crop=frame[max(0,int(y1)):int(y2), max(0,int(x1)):int(x2)]
            if crop.size>0:
                p_dir=os.path.join(PERSONS_DIR, f"track_{tid}")
                os.makedirs(p_dir, exist_ok=True)
                cv2.imwrite(os.path.join(p_dir, f"{int(time.time()*1000)}.jpg"), crop)

        for tid in list(track_last_seen.keys()):
            if tid in finalized_tracks:
                continue
            elapsed=(now_dt - track_last_seen[tid]).total_seconds()
            if elapsed>=TRACK_EXPIRY_SECONDS:
                p_dir=os.path.join(PERSONS_DIR,f"track_{tid}")
                f_dir=os.path.join(FACES_DIR,f"track_{tid}")
                start_t,end_t=track_timestamps.get(tid,(current_time,current_time))

                print(f"Track {tid} exited -> queuing for processing.")
                exit_queue.put((tid,p_dir,f_dir,start_t,end_t))
                finalized_tracks.add(tid)

        time.sleep(0.03)

    cap.release()

if __name__ == "__main__":
    threading.Thread(target=track_exit_processor_worker,
                     daemon=True,name="ExitProcessor").start()
    threading.Thread(target=query_loop,
                     daemon=True,name="QueryAgent").start()
    threading.Thread(target=db_reload_watcher,
                     daemon=True,name="DBWatcher").start()
    threading.Thread(target=cleanup_old_unknown_folders,
                     daemon=True,name="Cleanup").start()

    def _shutdown(sig, frame):
        print("\n[*] Shutting down pipeline cleanly.")
        exit_queue.put(None)
        time.sleep(1)
        exit(0)

    signal.signal(signal.SIGINT, _shutdown)

    try:
        process_webcam_stream()
    except KeyboardInterrupt:
        _shutdown(None, None)