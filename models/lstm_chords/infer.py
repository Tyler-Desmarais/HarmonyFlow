"""
infer.py — LSTM Chord Predictor Inference Module for HarmonyFlow.

Usage (CLI):
    python models/lstm_chords/infer.py --seed "Am" --num 8 --mode minor

API usage:
    from models.lstm_chords.infer import ChordPredictor
    predictor = ChordPredictor()
    chords = predictor.predict("Am", num_chords=8, sentiment="sad")
"""

import json
import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── Paths ────────────────────────────────────────────────────────────────────
MODEL_DIR   = os.path.join(os.path.dirname(__file__))
MODEL_PATH  = os.path.join(MODEL_DIR, "chord_model.pt")
VOCAB_PATH  = os.path.join(MODEL_DIR, "chord_vocab.json")

# ─── Model Definition (must match train.py) ───────────────────────────────────

class ChordLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm       = nn.LSTM(embed_dim, hidden_dim, num_layers,
                                  batch_first=True, dropout=dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout    = nn.Dropout(dropout)
        self.fc         = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        emb = self.embedding(x)
        out, hidden = self.lstm(emb, hidden)
        out = self.layer_norm(out[:, -1, :])
        out = self.dropout(out)
        return self.fc(out), hidden


# ─── Sentiment → Key Bias ─────────────────────────────────────────────────────

SENTIMENT_MAP = {
    # Polarity → (preferred_mode, key_bias_description)
    "happy":       ("major", "bright"),
    "upbeat":      ("major", "bright"),
    "joyful":      ("major", "bright"),
    "excited":     ("major", "bright"),
    "sad":         ("minor", "dark"),
    "melancholic": ("minor", "dark"),
    "melancholy":  ("minor", "dark"),
    "dark":        ("minor", "dark"),
    "lonely":      ("minor", "dark"),
    "angry":       ("minor", "dark"),
    "neutral":     ("major", "neutral"),
}

MINOR_CHORDS = {"m", "dim", "m7", "m9"}
MAJOR_CHORDS = {"", "maj7", "7", "sus2", "sus4", "aug"}


def chord_mode(chord_name: str) -> str:
    """Return 'minor' or 'major' based on chord suffix."""
    for suffix in ["dim", "m7", "m9", "m"]:
        if chord_name.endswith(suffix):
            return "minor"
    return "major"


def get_preferred_mode(sentiment: str) -> str:
    """Map a sentiment string to 'major' or 'minor'."""
    sentiment_lower = sentiment.lower()
    for key, (mode, _) in SENTIMENT_MAP.items():
        if key in sentiment_lower:
            return mode
    # Default: use TextBlob polarity if available
    try:
        from textblob import TextBlob
        polarity = TextBlob(sentiment).sentiment.polarity
        return "minor" if polarity < -0.1 else "major"
    except ImportError:
        return "major"


# ─── Predictor Class ──────────────────────────────────────────────────────────

class ChordPredictor:
    """
    Loads the trained LSTM model and generates chord progressions.
    Falls back to rule-based progressions if model checkpoint not found.
    """

    # Sensible fallback progressions (rule-based)
    FALLBACK_MAJOR = {
        "C": ["C", "Am", "F", "G"],
        "G": ["G", "Em", "C", "D"],
        "D": ["D", "Bm", "G", "A"],
        "A": ["A", "F#m", "D", "E"],
        "E": ["E", "C#m", "A", "B"],
        "F": ["F", "Dm", "Bb", "C"],
    }
    FALLBACK_MINOR = {
        "Am": ["Am", "F", "C", "G"],
        "Em": ["Em", "C", "G", "D"],
        "Dm": ["Dm", "Bb", "F", "C"],
        "Bm": ["Bm", "G", "D", "A"],
        "Gm": ["Gm", "Eb", "Bb", "F"],
    }

    def __init__(self, device: str = None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model   = None
        self.vocab   = None
        self.c2i     = None
        self.i2c     = None
        self.seq_len = 4

        self._load_model()

    def _load_model(self):
        if not os.path.exists(MODEL_PATH) or not os.path.exists(VOCAB_PATH):
            print("  ⚠  Model checkpoint not found — using rule-based fallback.")
            return

        try:
            checkpoint = torch.load(MODEL_PATH, map_location=self.device, weights_only=False)
            with open(VOCAB_PATH, "r") as f:
                self.vocab = json.load(f)

            self.c2i     = {c: i for i, c in enumerate(self.vocab)}
            self.i2c     = {i: c for i, c in enumerate(self.vocab)}
            self.seq_len = checkpoint.get("seq_len", 4)

            self.model = ChordLSTM(
                vocab_size  = checkpoint["vocab_size"],
                embed_dim   = checkpoint["embed_dim"],
                hidden_dim  = checkpoint["hidden_dim"],
                num_layers  = checkpoint["num_layers"],
                dropout     = checkpoint["dropout"],
            ).to(self.device)

            self.model.load_state_dict(checkpoint["model_state"])
            self.model.eval()
            print(f"  ✓ LSTM model loaded from {MODEL_PATH}")

        except Exception as e:
            print(f"  ⚠  Failed to load model ({e}) — using rule-based fallback.")
            self.model = None

    def _lstm_generate(self, seed_chord: str, num_chords: int,
                       preferred_mode: str, temperature: float) -> list:
        """Generate chords using the LSTM model."""
        if seed_chord not in self.c2i:
            # Try common alternatives
            alt = seed_chord.replace("#", "#").replace("b", "b")
            if alt in self.c2i:
                seed_chord = alt
            else:
                seed_chord = self.vocab[1]  # fallback to first chord

        seed_idx = self.c2i[seed_chord]
        generated = [seed_chord]
        # Pad context to seq_len
        context = [0] * (self.seq_len - 1) + [seed_idx]

        with torch.no_grad():
            for _ in range(num_chords - 1):
                x = torch.tensor([context[-self.seq_len:]], dtype=torch.long,
                                  device=self.device)
                logits, _ = self.model(x)
                logits = logits / max(temperature, 0.1)

                # Sentiment bias: boost chords matching preferred mode
                if preferred_mode in ("major", "minor"):
                    probs = F.softmax(logits, dim=-1).squeeze()
                    for i, chord in self.i2c.items():
                        mode = chord_mode(chord)
                        if mode == preferred_mode:
                            probs[i] *= 1.5
                    probs = probs / probs.sum()
                    next_idx = torch.multinomial(probs, 1).item()
                else:
                    probs = F.softmax(logits, dim=-1).squeeze()
                    next_idx = torch.multinomial(probs, 1).item()

                context.append(next_idx)
                generated.append(self.i2c[next_idx])

        return generated

    def _fallback_generate(self, seed_chord: str, num_chords: int,
                           preferred_mode: str) -> list:
        """Rule-based fallback progression generator."""
        import random
        if preferred_mode == "minor":
            pool = self.FALLBACK_MINOR
            base = pool.get(seed_chord) or random.choice(list(pool.values()))
        else:
            pool = self.FALLBACK_MAJOR
            base = pool.get(seed_chord) or random.choice(list(pool.values()))

        # Repeat and trim to num_chords
        repeated = (base * ((num_chords // len(base)) + 1))[:num_chords]
        return repeated

    def predict(self, seed_chord: str, num_chords: int = 8,
                sentiment: str = "neutral", temperature: float = 0.8) -> dict:
        """
        Generate a chord progression.

        Args:
            seed_chord:  Starting chord (e.g. "Am", "C", "G")
            num_chords:  Total number of chords to return (including seed)
            sentiment:   Textual sentiment to bias key selection
            temperature: Sampling temperature (lower = more predictable)

        Returns:
            {chords: list, key_suggestion: str, mode: str}
        """
        preferred_mode = get_preferred_mode(sentiment)

        if self.model is not None:
            chords = self._lstm_generate(seed_chord, num_chords,
                                         preferred_mode, temperature)
        else:
            chords = self._fallback_generate(seed_chord, num_chords,
                                             preferred_mode)

        # Detect probable key from output
        from collections import Counter
        roots = [c.replace("m", "").replace("dim", "").replace("7", "")
                 for c in chords]
        key_root = Counter(roots).most_common(1)[0][0]
        key_suggestion = f"{key_root} {'minor' if preferred_mode == 'minor' else 'major'}"

        return {
            "chords":         chords,
            "key_suggestion": key_suggestion,
            "mode":           preferred_mode,
        }


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HarmonyFlow Chord Predictor")
    parser.add_argument("--seed",      default="Am",    help="Seed chord")
    parser.add_argument("--num",       type=int, default=8, help="Number of chords")
    parser.add_argument("--sentiment", default="neutral", help="Sentiment / vibe")
    parser.add_argument("--temp",      type=float, default=0.8, help="Temperature")
    args = parser.parse_args()

    predictor = ChordPredictor()
    result = predictor.predict(args.seed, args.num, args.sentiment, args.temp)

    print(f"\n🎵 Chord Progression ({result['key_suggestion']}):")
    print("   " + "  →  ".join(result["chords"]))
