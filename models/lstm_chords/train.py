"""
train.py — Trains an LSTM chord predictor on the HarmonyFlow chord dataset.

Architecture: Embedding → 2-Layer LSTM → Linear → Softmax
Task: Given a sequence of N chords, predict the next chord.
Saves: models/lstm_chords/chord_model.pt  +  chord_vocab.json copy
"""

import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR    = os.path.join(os.path.dirname(__file__), "..", "..")
DATA_PATH   = os.path.join(ROOT_DIR, "data", "chord_sequences_tokenized.npy")
VOCAB_PATH  = os.path.join(ROOT_DIR, "data", "chord_vocab.json")
MODEL_DIR   = os.path.join(ROOT_DIR, "models", "lstm_chords")
MODEL_PATH  = os.path.join(MODEL_DIR, "chord_model.pt")
VOCAB_COPY  = os.path.join(MODEL_DIR, "chord_vocab.json")

os.makedirs(MODEL_DIR, exist_ok=True)

# ─── Hyperparameters ─────────────────────────────────────────────────────────
SEQ_LEN      = 4      # Context window: model sees 4 chords → predicts next
EMBED_DIM    = 32
HIDDEN_DIM   = 128
NUM_LAYERS   = 2
DROPOUT      = 0.3
BATCH_SIZE   = 64
EPOCHS       = 30
LR           = 0.001
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Dataset ──────────────────────────────────────────────────────────────────

class ChordDataset(Dataset):
    """Sliding window dataset: every consecutive window of (SEQ_LEN + 1) chords
    becomes one (X, y) training pair."""

    def __init__(self, sequences: np.ndarray, seq_len: int = SEQ_LEN):
        self.pairs = []
        for seq in sequences:
            # Strip padding zeros from end
            nonzero = np.trim_zeros(seq, "b")
            if len(nonzero) < seq_len + 1:
                continue
            for i in range(len(nonzero) - seq_len):
                x = nonzero[i : i + seq_len].tolist()
                y = int(nonzero[i + seq_len])
                self.pairs.append((x, y))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        x, y = self.pairs[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


# ─── Model ────────────────────────────────────────────────────────────────────

class ChordLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int,
                 num_layers: int, dropout: float):
        super().__init__()
        self.embedding   = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm        = nn.LSTM(embed_dim, hidden_dim, num_layers,
                                   batch_first=True, dropout=dropout)
        self.layer_norm  = nn.LayerNorm(hidden_dim)
        self.dropout     = nn.Dropout(dropout)
        self.fc          = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        emb = self.embedding(x)                      # (B, T, E)
        out, hidden = self.lstm(emb, hidden)         # (B, T, H)
        out = self.layer_norm(out[:, -1, :])         # last timestep
        out = self.dropout(out)
        logits = self.fc(out)                        # (B, vocab_size)
        return logits, hidden


# ─── Training ─────────────────────────────────────────────────────────────────

def train():
    print(f"\n{'='*50}")
    print("  HarmonyFlow — LSTM Chord Model Training")
    print(f"  Device: {DEVICE}")
    print(f"{'='*50}\n")

    # Load data
    if not os.path.exists(DATA_PATH):
        print(f"✗ Tokenized data not found at {DATA_PATH}")
        print("  Please run:  python data/preprocess.py")
        sys.exit(1)

    if not os.path.exists(VOCAB_PATH):
        print(f"✗ Vocab not found at {VOCAB_PATH}")
        sys.exit(1)

    sequences = np.load(DATA_PATH)
    with open(VOCAB_PATH, "r") as f:
        vocab = json.load(f)
    vocab_size = len(vocab)

    print(f"  Sequences: {len(sequences)}, Vocab size: {vocab_size}")

    # Build dataset
    dataset = ChordDataset(sequences, SEQ_LEN)
    print(f"  Training pairs: {len(dataset)}")

    # Train/val split
    val_size  = int(0.1 * len(dataset))
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [len(dataset) - val_size, val_size]
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=(DEVICE.type == "cuda"))
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0)

    # Model
    model = ChordLSTM(vocab_size, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
    criterion = nn.CrossEntropyLoss()

    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        # ── Train ──
        model.train()
        total_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"  Epoch {epoch:02d}/{EPOCHS} [train]",
                          leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_train = total_loss / len(train_loader)

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        correct  = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits, _ = model(x)
                val_loss += criterion(logits, y).item()
                preds = logits.argmax(dim=-1)
                correct += (preds == y).sum().item()

        avg_val  = val_loss / len(val_loader)
        accuracy = correct / len(val_ds) * 100
        scheduler.step(avg_val)

        print(f"  Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {avg_train:.4f} | "
              f"Val Loss: {avg_val:.4f} | "
              f"Val Acc: {accuracy:.1f}%")

        # Save best model
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save({
                "model_state": model.state_dict(),
                "vocab_size":  vocab_size,
                "embed_dim":   EMBED_DIM,
                "hidden_dim":  HIDDEN_DIM,
                "num_layers":  NUM_LAYERS,
                "dropout":     DROPOUT,
                "seq_len":     SEQ_LEN,
            }, MODEL_PATH)

    # Copy vocab alongside model
    with open(VOCAB_COPY, "w") as f:
        json.dump(vocab, f, indent=2)

    print(f"\n✅ Training complete! Best val loss: {best_val_loss:.4f}")
    print(f"   Model saved → {MODEL_PATH}")


if __name__ == "__main__":
    train()
