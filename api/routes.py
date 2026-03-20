"""
routes.py — HarmonyFlow API Endpoints

POST /generate  — main endpoint: vibe → lyrics + chords
GET  /health    — liveness check
GET  /chords    — list available seed chords
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api")


# ─── Request / Response Models ────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    vibe:       str  = Field(...,  min_length=3, max_length=300,
                             example="melancholic acoustic ballad about winter")
    seed_chord: str  = Field("Am", example="Am")
    num_chords: int  = Field(8,    ge=4, le=16)
    temperature: float = Field(0.85, ge=0.1, le=1.5)


class SentimentInfo(BaseModel):
    label:    str
    polarity: float


class GenerateResponse(BaseModel):
    verse:          str
    chords:         list[str]
    key_suggestion: str
    mode:           str
    sentiment:      SentimentInfo
    used_llm:       bool
    fragments_used: int


class HealthResponse(BaseModel):
    status:               str
    chord_model_loaded:   bool
    lyric_index_loaded:   bool


# ─── Endpoints ────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Liveness and readiness check."""
    from api.app import state
    return HealthResponse(
        status               = "ok",
        chord_model_loaded   = state.chord_predictor is not None,
        lyric_index_loaded   = state.lyric_generator is not None,
    )


@router.get("/chords", tags=["Chords"])
async def list_chords():
    """Return the list of valid seed chords for the frontend dropdown."""
    roots    = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    major    = [r for r in roots]
    minor    = [f"{r}m" for r in roots]
    return {"major": major, "minor": minor}


@router.post("/generate", response_model=GenerateResponse, tags=["Generate"])
async def generate(req: GenerateRequest):
    """
    Main endpoint: given a vibe description and optional seed chord,
    return a verse of lyrics paired with a chord progression.
    """
    from api.app import state

    if state.lyric_generator is None or state.chord_predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Models are still loading. Please retry in a moment."
        )

    try:
        # ── 1. Generate lyrics via RAG ────────────────────────────
        lyric_result = state.lyric_generator.generate(req.vibe)
        verse        = lyric_result["verse"]
        sentiment    = lyric_result["sentiment"]
        fragments    = lyric_result.get("fragments", [])
        used_llm     = lyric_result.get("used_llm", False)

        # ── 2. Generate chords via LSTM ───────────────────────────
        chord_result = state.chord_predictor.predict(
            seed_chord  = req.seed_chord,
            num_chords  = req.num_chords,
            sentiment   = f"{req.vibe} {sentiment['label']}",
            temperature = req.temperature,
        )

        return GenerateResponse(
            verse          = verse,
            chords         = chord_result["chords"],
            key_suggestion = chord_result["key_suggestion"],
            mode           = chord_result["mode"],
            sentiment      = SentimentInfo(**sentiment),
            used_llm       = used_llm,
            fragments_used = len(fragments),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
