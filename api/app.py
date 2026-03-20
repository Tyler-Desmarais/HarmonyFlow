"""
app.py — HarmonyFlow FastAPI Application

Manages application lifecycle: loads models on startup, configures CORS,
and mounts all routes.
"""

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Add project root to path so model imports work
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)


# ─── Application State (singleton models) ────────────────────────────────────

class AppState:
    chord_predictor = None
    lyric_generator = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both models on startup so they're warm for the first request."""
    print("\n🎵 HarmonyFlow starting up…")

    print("  [1/2] Loading chord predictor (LSTM)…")
    try:
        from models.lstm_chords.infer import ChordPredictor
        state.chord_predictor = ChordPredictor()
    except Exception as e:
        print(f"  ⚠  Chord predictor failed to load: {e}")

    print("  [2/2] Initialising lyric generator (RAG)…")
    try:
        from models.rag_lyrics.generate import LyricGenerator
        state.lyric_generator = LyricGenerator()
    except Exception as e:
        print(f"  ⚠  Lyric generator failed to load: {e}")

    print("  ✅ HarmonyFlow ready at http://localhost:8000\n")
    yield
    print("\n🎵 HarmonyFlow shutting down.")


# ─── App Instance ─────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "HarmonyFlow API",
    description = "Hybrid RAG + LSTM songwriting assistant",
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# ─── Mount routes ─────────────────────────────────────────────────────────────

from api.routes import router          # noqa: E402 (after sys.path setup)
app.include_router(router)

# Serve the frontend as static files at /
frontend_dir = os.path.join(ROOT_DIR, "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
