"""notebooks/eda_chords.ipynb placeholder content"""
# This notebook explores the chord dataset.
# Open in Jupyter after running data/chords/chord_dataset.py

import json, collections, sys, os
sys.path.insert(0, os.path.join(os.path.dirname("__file__"), ".."))

# Load dataset
with open("data/chords/chord_sequences.json") as f:
    data = json.load(f)

print(f"Total sequences: {len(data)}")
print(f"Major sequences: {sum(1 for d in data if d['mode']=='major')}")
print(f"Minor sequences: {sum(1 for d in data if d['mode']=='minor')}")

# Chord frequency
from collections import Counter
all_chords = Counter()
for item in data:
    all_chords.update(item["chords"])

print("\nTop 20 most common chords:")
for chord, count in all_chords.most_common(20):
    print(f"  {chord:10s} {count}")
