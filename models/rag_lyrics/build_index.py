"""
build_index.py — Builds a pure-numpy vector index for HarmonyFlow RAG.

No C++ build tools required. Embeddings are stored as a .npy file alongside
a metadata JSON file. Retrieval uses cosine similarity via numpy.

Run once (or whenever lyrics dataset changes):
    python models/rag_lyrics/build_index.py
"""

import json
import os
import sys
import numpy as np
from tqdm import tqdm

ROOT_DIR    = os.path.join(os.path.dirname(__file__), "..", "..")
LYRICS_PATH = os.path.join(ROOT_DIR, "data", "processed_lyrics.json")
INDEX_DIR   = os.path.join(ROOT_DIR, "models", "rag_lyrics", "vector_index")
EMB_PATH    = os.path.join(INDEX_DIR, "embeddings.npy")
META_PATH   = os.path.join(INDEX_DIR, "metadata.json")

EMBED_MODEL = "all-MiniLM-L6-v2"
BATCH_SIZE  = 64


def build_index():
    print(f"\n{'='*55}")
    print("  HarmonyFlow — Building Numpy Lyric Vector Index")
    print(f"{'='*55}\n")

    if not os.path.exists(LYRICS_PATH):
        print(f"✗ Lyrics not found at {LYRICS_PATH}")
        print("  Please run:  python data/preprocess.py")
        sys.exit(1)

    with open(LYRICS_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)

    print(f"  Loaded {len(records)} lyric chunks")
    print("  Loading sentence-transformers…")

    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer(EMBED_MODEL)

    os.makedirs(INDEX_DIR, exist_ok=True)

    texts = [r["text"] for r in records]
    metas = [{"title": r.get("title",""), "artist": r.get("artist",""), "text": r["text"]}
             for r in records]

    print(f"  Embedding {len(texts)} chunks…")
    all_embeddings = []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="  Indexing"):
        batch = texts[start:start + BATCH_SIZE]
        embs  = embedder.encode(batch, show_progress_bar=False)
        all_embeddings.append(embs)

    embeddings = np.vstack(all_embeddings).astype(np.float32)

    # L2-normalise so dot product == cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-9)

    np.save(EMB_PATH, embeddings)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metas, f, ensure_ascii=False)

    print(f"\n✅ Index built! {len(records)} documents")
    print(f"   Embeddings: {EMB_PATH}  ({embeddings.shape})")
    print(f"   Metadata:   {META_PATH}")


if __name__ == "__main__":
    build_index()
