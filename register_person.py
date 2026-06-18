import os
import cv2
import time
import argparse
import numpy as np
import torch
from datetime import datetime
from pinecone import Pinecone, ServerlessSpec
from core.model2 import ShuffleFaceNet
PINECONE_API_KEY="" 
PINECONE_CLOUD="aws"
PINECONE_REGION="us-east-1"
FACE_INDEX_NAME="face-embeddings"
FACE_EMBEDDING_DIM=128

PERSONS_DIR=os.path.join("persons","camera_Webcam")
FACES_DIR=os.path.join("faces",   "camera_Webcam")
RELOAD_SENTINEL="reload_embeddings.flag"
SHUFFLEFACENET_INPUT = (112, 112)
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")

net = ShuffleFaceNet().to(DEVICE)
ckpt = torch.load("best_1.ckpt", map_location=DEVICE)
net.load_state_dict(ckpt["net_state_dict"])
net.eval()

pc = Pinecone(api_key=PINECONE_API_KEY)

def _ensure_index(name: str, dim: int):
    existing = [idx.name for idx in pc.list_indexes()]
    if name not in existing:
        print(f"Creating index '{name}' (dim={dim})")
        pc.create_index(
            name=name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION)
        )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)
        print(f"Index '{name}' ready.")
    return pc.Index(name)
face_index = _ensure_index(FACE_INDEX_NAME, FACE_EMBEDDING_DIM)

def compute_embedding(img_bgr):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, SHUFFLEFACENET_INPUT, interpolation=cv2.INTER_LINEAR)
    img = (img.astype(np.float32) - 127.5) / 128.0
    img = img.transpose(2, 0, 1)
    t   = torch.from_numpy(img).float().unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = net(t)
    return emb.squeeze(0).cpu().numpy()


def datetime_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def find_face_folder(track_id):
    candidates = [
        os.path.join(FACES_DIR,   f"track_{track_id}"),
        os.path.join(PERSONS_DIR, f"track_{track_id}"),
    ]
    for c in candidates:
        if os.path.isdir(c):
            imgs = [f for f in os.listdir(c)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            if imgs:
                return c
    return None


def person_already_registered(name):
    try:
        all_ids = []
        for item in face_index.list():
            if isinstance(item, list):
                all_ids.extend(item)
            elif isinstance(item, str):
                all_ids.append(item)
            else:
                try:
                    all_ids.extend(item.ids)
                except AttributeError:
                    all_ids.extend(list(item))

        if not all_ids:
            return 0

        count = 0
        batch_size = 100
        for i in range(0, len(all_ids), batch_size):
            batch = all_ids[i : i + batch_size]
            res   = face_index.fetch(ids=batch)
            for _, vec_data in res.vectors.items():
                if vec_data.metadata.get("person_name") == name:
                    count += 1
        return count
    except Exception:
        return 0


def register_from_folder(face_folder: str, name: str):
    img_files = sorted([
        f for f in os.listdir(face_folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    if not img_files:
        print(f"No images in {face_folder}")
        return False

    existing_count = person_already_registered(name)
    if existing_count > 0:
        print(f"'{name}' already has {existing_count} embeddings in Pinecone.")
        confirm = input("Append more embeddings for this person? (y/n): ").strip().lower()
        if confirm != "y":
            print("Registration cancelled.")
            return False

    vectors_to_upsert = []
    inserted = 0

    for fname in img_files:
        img = cv2.imread(os.path.join(face_folder, fname))
        if img is None:
            continue
        try:
            emb = compute_embedding(img)
        except Exception as e:
            print(f"  [SKIP] {fname}: {e}")
            continue

        doc_id = f"{name}_{int(time.time()*1000)}_{inserted}"
        vectors_to_upsert.append({
            "id":     doc_id,
            "values": emb.tolist(),
            "metadata": {
                "person_name":   name,
                "image":         fname,
                "source_folder": face_folder,
                "registered_at": datetime_str()
            }
        })
        inserted += 1

    if inserted == 0:
        print("No embeddings could be computed. Check image quality.")
        return False

    batch_size = 100
    for i in range(0, len(vectors_to_upsert), batch_size):
        face_index.upsert(vectors=vectors_to_upsert[i : i + batch_size])

    print(f"Registered '{name}' — {inserted} embeddings upserted to Pinecone.")

    with open(RELOAD_SENTINEL, "w") as f:
        f.write(str(time.time()))
    print("Signalled live_attendace.py to reload embeddings.")
    return True


def interactive_mode():
    print(f"Searching {FACES_DIR} and {PERSONS_DIR} for unregistered tracks\n")

    track_ids = set()
    for base in [FACES_DIR, PERSONS_DIR]:
        if not os.path.isdir(base):
            continue
        for entry in os.listdir(base):
            if entry.startswith("track_") and os.path.isdir(os.path.join(base, entry)):
                track_ids.add(entry.replace("track_", ""))

    if not track_ids:
        print("No track folders found. Run live_attendace.py first to capture persons")
        return

    print(f"Found track IDs: {sorted(track_ids, key=lambda x: int(x) if x.isdigit() else x)}")
    print("Type 'q' to quit at any prompt\n")

    for tid in sorted(track_ids, key=lambda x: int(x) if x.isdigit() else x):
        folder = find_face_folder(tid)
        if folder is None:
            print(f"Track {tid}: no images found, skipping.")
            continue

        imgs = [f for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"Track {tid}: {len(imgs)} images in {folder}")

        name = input(f"  Enter name for track {tid} (blank to skip, q to quit): ").strip()
        if name.lower() == "q":
            break
        if not name:
            print("  Skipped.\n")
            continue

        register_from_folder(folder, name)
        print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Register person faces into Pinecone face-embeddings index"
    )
    parser.add_argument("--track_id", type=str, default=None,
                        help="Track ID to register (e.g. 5)")
    parser.add_argument("--name",     type=str, default=None,
                        help="Person name")
    args = parser.parse_args()

    if args.track_id:
        folder = find_face_folder(args.track_id)
        if folder is None:
            print(f"[ERROR] No image folder found for track_id={args.track_id}")
            exit(1)
        name = args.name or input(f"Enter name for track {args.track_id}: ").strip()
        if not name:
            print("No name provided. Exiting.")
            exit(1)
        register_from_folder(folder, name)
    else:
        interactive_mode()