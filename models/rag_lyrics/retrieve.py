"""
retrieve.py — Numpy-based semantic retrieval for HarmonyFlow.

Loads pre-built embeddings from models/rag_lyrics/vector_index/ and
performs cosine similarity search using numpy dot products.

Usage (CLI):
    python models/rag_lyrics/retrieve.py --prompt "sad winter ballad"

API usage:
    from models.rag_lyrics.retrieve import LyricRetriever
    retriever = LyricRetriever()
    fragments = retriever.retrieve("melancholic rainy night", top_k=5)
"""

import os
import json
import argparse
import numpy as np

ROOT_DIR  = os.path.join(os.path.dirname(__file__), "..", "..")
INDEX_DIR = os.path.join(ROOT_DIR, "models", "rag_lyrics", "vector_index")
EMB_PATH  = os.path.join(INDEX_DIR, "embeddings.npy")
META_PATH = os.path.join(INDEX_DIR, "metadata.json")
EMBED_MODEL = "all-MiniLM-L6-v2"


class LyricRetriever:
    """Lazy-loaded retriever backed by a numpy embedding matrix."""

    def __init__(self):
        self._embeddings = None
        self._metadata   = None
        self._embedder   = None

    def _load(self):
        if self._embeddings is not None:
            return

        if not os.path.exists(EMB_PATH) or not os.path.exists(META_PATH):
            raise FileNotFoundError(
                f"Vector index not found at {INDEX_DIR}. "
                "Please run:  python models/rag_lyrics/build_index.py"
            )

        from sentence_transformers import SentenceTransformer
        self._embeddings = np.load(EMB_PATH)          # (N, D) float32
        with open(META_PATH, "r", encoding="utf-8") as f:
            self._metadata = json.load(f)
        self._embedder = SentenceTransformer(EMBED_MODEL)

    def retrieve(self, prompt: str, top_k: int = 5) -> list[dict]:
        """
        Return top-K lyric fragments most similar to prompt.

        Returns:
            [{"text": str, "title": str, "artist": str, "score": float}, ...]
        """
        self._load()

        query = self._embedder.encode([prompt], show_progress_bar=False)[0].astype(np.float32)
        query /= max(np.linalg.norm(query), 1e-9)     # L2 normalise

        scores  = self._embeddings @ query             # cosine similarity
        indices = np.argsort(scores)[::-1][:top_k]

        return [
            {
                "text":   self._metadata[i]["text"],
                "title":  self._metadata[i].get("title", ""),
                "artist": self._metadata[i].get("artist", ""),
                "score":  float(scores[i]),
            }
            for i in indices
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--top-k",  type=int, default=5)
    args = parser.parse_args()

    retriever = LyricRetriever()
    fragments = retriever.retrieve(args.prompt, args.top_k)

    print(f"\n🔍 Top {len(fragments)} results for: '{args.prompt}'\n")
    for i, frag in enumerate(fragments, 1):
        print(f"  [{i}] score={frag['score']:.3f} — {frag['artist']}: {frag['title']}")
        print(f"       \"{frag['text'][:120]}\"")
        print()
