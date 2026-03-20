"""
preprocess.py — Prepares raw data for model training and indexing.

1. Cleans and flattens lyrics JSON files into a unified list of {title, artist, lyrics} chunks
2. Tokenizes chord sequences from chord_sequences.json into integer arrays
3. Outputs processed files ready for LSTM training and ChromaDB indexing
"""

import json
import os
import re
import numpy as np
from tqdm import tqdm


# ─── Paths ───────────────────────────────────────────────────────────────────
LYRICS_DIR      = os.path.join("data", "lyrics")
CHORDS_PATH     = os.path.join("data", "chords", "chord_sequences.json")
VOCAB_PATH      = os.path.join("data", "chords", "chord_vocab.json")
OUT_LYRICS_PATH = os.path.join("data", "processed_lyrics.json")
OUT_SEQ_PATH    = os.path.join("data", "chord_sequences_tokenized.npy")
OUT_VOCAB_PATH  = os.path.join("data", "chord_vocab.json")


# ─── Lyrics Processing ────────────────────────────────────────────────────────

def clean_lyrics(text: str) -> str:
    """Strip noise from raw lyrics text."""
    if not text:
        return ""
    # Remove [Verse], [Chorus], [Bridge] headers
    text = re.sub(r"\[.*?\]", "", text)
    # Remove lines that are just numbers or very short (artifacts)
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) > 5]
    # Collapse multiple blank lines
    cleaned = "\n".join(lines)
    # Remove non-ASCII characters
    cleaned = cleaned.encode("ascii", errors="ignore").decode()
    return cleaned.strip()


def chunk_lyrics(lyrics: str, chunk_size: int = 4) -> list:
    """
    Split lyrics into chunks of `chunk_size` lines.
    Each chunk becomes one document in the vector store.
    """
    lines = [l for l in lyrics.splitlines() if l.strip()]
    chunks = []
    for i in range(0, len(lines), chunk_size):
        chunk = " ".join(lines[i:i + chunk_size])
        if len(chunk) > 30:  # ignore tiny fragments
            chunks.append(chunk)
    return chunks


def process_lyrics() -> list:
    """Load all Genius JSON files, clean and chunk them."""
    records = []

    json_files = [f for f in os.listdir(LYRICS_DIR)
                  if f.endswith(".json") and not f.startswith("chord")]

    if not json_files:
        print("  ⚠  No lyrics JSON files found. Run collect_lyrics.py first.")
        print("     Creating placeholder dataset for demo purposes...")
        placeholder = [
            {"title": "Demo Song", "artist": "Demo Artist",
             "text": "Cold night, quiet street / Stars above and beneath my feet / "
                     "Lost in the sound of rain / Searching for the sun again"},
        ]
        return placeholder

    for fname in json_files:
        path = os.path.join(LYRICS_DIR, fname)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        songs = data.get("songs", [])
        artist_name = data.get("name", "Unknown")
        print(f"  Processing {len(songs)} songs by {artist_name}...")

        for song in tqdm(songs, desc=f"  {artist_name}"):
            raw_lyrics = song.get("lyrics", "")
            cleaned = clean_lyrics(raw_lyrics)
            if not cleaned:
                continue
            chunks = chunk_lyrics(cleaned)
            for chunk in chunks:
                records.append({
                    "title": song.get("title", "Unknown"),
                    "artist": artist_name,
                    "text": chunk,
                })

    # Remove duplicates
    seen = set()
    unique = []
    for r in records:
        key = r["text"][:80]
        if key not in seen:
            seen.add(key)
            unique.append(r)

    print(f"  ✓ Total lyric chunks: {len(unique)}")
    return unique


# ─── Chord Processing ─────────────────────────────────────────────────────────

def process_chords() -> tuple:
    """
    Load chord sequences, build vocabulary, and tokenize.
    Returns (tokenized_sequences, vocab_list).
    """
    if not os.path.exists(CHORDS_PATH):
        print(f"  ✗ Chord file not found at {CHORDS_PATH}. Run chord_dataset.py first.")
        return [], []

    with open(CHORDS_PATH, "r") as f:
        data = json.load(f)

    # Load or build vocab
    if os.path.exists(VOCAB_PATH):
        with open(VOCAB_PATH, "r") as f:
            vocab = json.load(f)
    else:
        all_chords = set()
        for item in data:
            all_chords.update(item["chords"])
        vocab = sorted(list(all_chords))

    chord_to_idx = {c: i for i, c in enumerate(vocab)}

    # Tokenize sequences
    tokenized = []
    for item in data:
        seq = item["chords"]
        indices = [chord_to_idx[c] for c in seq if c in chord_to_idx]
        if len(indices) >= 4:
            tokenized.append(indices)

    # Pad or truncate to fixed length (16) for batching
    max_len = 16
    seq_array = []
    for seq in tokenized:
        if len(seq) < max_len:
            seq = seq + [0] * (max_len - len(seq))
        else:
            seq = seq[:max_len]
        seq_array.append(seq)

    arr = np.array(seq_array, dtype=np.int32)
    print(f"  ✓ Chord sequences: {len(arr)}, vocab size: {len(vocab)}")
    return arr, vocab


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n=== HarmonyFlow Data Preprocessor ===\n")

    print("[1/2] Processing lyrics...")
    lyrics_records = process_lyrics()
    with open(OUT_LYRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(lyrics_records, f, indent=2, ensure_ascii=False)
    print(f"  → Saved to {OUT_LYRICS_PATH}\n")

    print("[2/2] Processing chord sequences...")
    sequences, vocab = process_chords()
    if len(sequences) > 0:
        np.save(OUT_SEQ_PATH, sequences)
        with open(OUT_VOCAB_PATH, "w") as f:
            json.dump(vocab, f, indent=2)
        print(f"  → Sequences saved to {OUT_SEQ_PATH}")
        print(f"  → Vocab saved to {OUT_VOCAB_PATH}")

    print("\n✅ Preprocessing complete!")
