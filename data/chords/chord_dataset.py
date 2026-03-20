"""
chord_dataset.py — Generates a large synthetic dataset of musically valid
chord sequences using music theory rules. This serves as training data for
the HarmonyFlow LSTM chord predictor.
"""

import json
import os
import random
import itertools
from tqdm import tqdm

# ─────────────────────────────────────────────
# Music Theory Foundation
# ─────────────────────────────────────────────

ROOTS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Scale intervals (semitones from root)
MAJOR_INTERVALS = [0, 2, 4, 5, 7, 9, 11]
MINOR_INTERVALS = [0, 2, 3, 5, 7, 8, 10]

# Chord qualities for each scale degree in major and minor
MAJOR_QUALITIES = ["", "m", "m", "", "", "m", "dim"]  # I ii iii IV V vi vii°
MINOR_QUALITIES = ["m", "dim", "", "m", "m", "", ""]  # i ii° III iv v VI VII

# Common chord progressions (as scale degree indices, 0-based)
MAJOR_PROGRESSIONS = [
    [0, 4, 5, 3],       # I-V-vi-IV  (most common pop)
    [0, 5, 3, 4],       # I-vi-IV-V  (50s progression)
    [0, 3, 4, 0],       # I-IV-V-I   (blues/country)
    [0, 3, 0, 4],       # I-IV-I-V
    [0, 5, 1, 4],       # I-vi-ii-V  (jazz-influenced)
    [1, 4, 0, 0],       # ii-V-I-I   (jazz turnaround)
    [0, 2, 3, 4],       # I-iii-IV-V
    [0, 3, 5, 4],       # I-IV-vi-V
    [0, 4, 3, 4],       # I-V-IV-V
    [5, 3, 0, 4],       # vi-IV-I-V  (alternative pop)
    [0, 5, 3, 0],       # I-vi-IV-I
    [0, 3, 5, 3],       # I-IV-vi-IV
    [0, 2, 5, 4],       # I-iii-vi-V
    [0, 0, 3, 3, 4, 4, 0, 0],  # 8-chord I-I-IV-IV-V-V-I-I (blues)
    [0, 3, 4, 3],       # I-IV-V-IV
    [5, 5, 3, 3, 0, 0, 4, 4],  # vi-vi-IV-IV-I-I-V-V
    [0, 3, 1, 4],       # I-IV-ii-V
    [0, 4, 5, 4],       # I-V-vi-V
    [3, 3, 0, 0, 4, 4, 5, 5],  # IV-IV-I-I-V-V-vi-vi
    [0, 5, 3, 4, 0, 5, 3, 4],  # 8-bar I-vi-IV-V
]

MINOR_PROGRESSIONS = [
    [0, 6, 5, 4],       # i-VII-VI-v   (natural minor)
    [0, 3, 4, 0],       # i-iv-v-i     (classical minor)
    [0, 5, 6, 4],       # i-VI-VII-v
    [0, 5, 3, 4],       # i-VI-iv-v
    [0, 6, 3, 4],       # i-VII-iv-v
    [0, 3, 6, 4],       # i-iv-VII-v
    [0, 6, 5, 6],       # i-VII-VI-VII (metal/rock)
    [0, 5, 6, 5],       # i-VI-VII-VI
    [0, 0, 3, 3, 4, 4, 0, 0],  # 8-chord i-i-iv-iv-v-v-i-i
    [5, 6, 0, 4],       # VI-VII-i-v
    [0, 3, 5, 6],       # i-iv-VI-VII
    [0, 6, 5, 4],       # i-VII-VI-v
    [0, 2, 5, 0],       # i-III-VI-i
    [0, 5, 3, 6],       # i-VI-iv-VII
    [0, 4, 5, 4],       # i-v-VI-v
    [0, 3, 4, 3],       # i-iv-v-iv
    [5, 5, 6, 6, 0, 0, 4, 4],  # VI-VI-VII-VII-i-i-v-v
    [0, 0, 5, 5, 6, 6, 4, 4],  # i-i-VI-VI-VII-VII-v-v
    [0, 2, 3, 4],       # i-III-iv-v
    [0, 5, 6, 0],       # i-VI-VII-i
]


def semitone_shift(root: str, semitones: int) -> str:
    """Shift a root note by a given number of semitones."""
    idx = ROOTS.index(root)
    return ROOTS[(idx + semitones) % 12]


def build_chord(root: str, quality: str) -> str:
    """Build a chord name string."""
    if quality == "dim":
        return f"{root}dim"
    return f"{root}{quality}"


def progression_to_chords(root: str, mode: str, degree_indices: list) -> list:
    """Convert scale degree indices to chord names for a given root and mode."""
    if mode == "major":
        intervals = MAJOR_INTERVALS
        qualities = MAJOR_QUALITIES
    else:
        intervals = MINOR_INTERVALS
        qualities = MINOR_QUALITIES

    chords = []
    for idx in degree_indices:
        chord_root = semitone_shift(root, intervals[idx])
        chord_quality = qualities[idx]
        chords.append(build_chord(chord_root, chord_quality))
    return chords


def generate_dataset(repetitions_per_pattern: int = 50) -> list:
    """
    Generate a large dataset of chord sequences by cycling through all
    roots and modes for every progression template.
    """
    dataset = []

    for root in ROOTS:
        for template in MAJOR_PROGRESSIONS:
            for _ in range(repetitions_per_pattern // len(ROOTS)):
                # Vary length: sometimes repeat progression 2x
                prog = template[:]
                if random.random() > 0.5:
                    prog = prog + prog  # 8+ chords
                chords = progression_to_chords(root, "major", prog)
                dataset.append({
                    "root": root,
                    "mode": "major",
                    "chords": chords,
                    "degrees": prog,
                })

        for template in MINOR_PROGRESSIONS:
            for _ in range(repetitions_per_pattern // len(ROOTS)):
                prog = template[:]
                if random.random() > 0.5:
                    prog = prog + prog
                chords = progression_to_chords(root, "minor", prog)
                dataset.append({
                    "root": root,
                    "mode": "minor",
                    "chords": chords,
                    "degrees": prog,
                })

    random.shuffle(dataset)
    return dataset


if __name__ == "__main__":
    print("Generating chord sequence dataset...")
    os.makedirs("data/chords", exist_ok=True)

    data = generate_dataset(repetitions_per_pattern=100)
    output_path = os.path.join("data", "chords", "chord_sequences.json")

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Generated {len(data)} chord sequences → {output_path}")

    # Print vocab
    all_chords = set()
    for item in data:
        all_chords.update(item["chords"])
    print(f"Chord vocabulary size: {len(all_chords)}")
    vocab_path = os.path.join("data", "chords", "chord_vocab.json")
    vocab = sorted(list(all_chords))
    with open(vocab_path, "w") as f:
        json.dump(vocab, f, indent=2)
    print(f"Vocabulary saved → {vocab_path}")
