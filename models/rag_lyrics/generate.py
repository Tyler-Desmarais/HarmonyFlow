"""
generate.py — RAG Lyric Generation for HarmonyFlow.

Pipeline:
  1. Retrieve relevant lyric fragments from the numpy vector index
  2. Build a structured prompt with those fragments as context
  3. Call the HuggingFace InferenceClient (tries multiple models with fallback)
  4. Extract sentiment from the generated verse
  5. Return {verse, sentiment, polarity}

Requires HF_API_TOKEN in .env  (free at huggingface.co/settings/tokens)
Falls back to smart RAG-informed template generation if no token is provided
or if all models are unavailable.

Usage (CLI):
    python models/rag_lyrics/generate.py --vibe "melancholic winter ballad"
"""

import os
import re
import sys
import random
import argparse
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT_DIR)

from models.rag_lyrics.retrieve import LyricRetriever

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TOP_K        = 4

# We'll use Llama 3.3 70B via Groq for high-quality, instant creative generation
GROQ_MODEL   = "llama-3.3-70b-versatile"


# ─── Sentiment Analysis ───────────────────────────────────────────────────────

def analyze_sentiment(text: str) -> dict:
    try:
        from textblob import TextBlob
        polarity = TextBlob(text).sentiment.polarity
        label = "sad" if polarity < -0.15 else ("happy" if polarity > 0.15 else "neutral")
        return {"label": label, "polarity": round(polarity, 3)}
    except Exception:
        return {"label": "neutral", "polarity": 0.0}


# ─── Smart RAG Template Generator ────────────────────────────────────────────

RHYME_PAIRS = [
    ("night", "light"), ("rain", "again"), ("cold", "told"), ("away", "stay"),
    ("mind", "find"), ("heart", "start"), ("sky", "by"), ("sea", "free"),
    ("door", "before"), ("stone", "alone"), ("road", "hold"), ("deep", "sleep"),
    ("fire", "desire"), ("floor", "more"), ("home", "alone"), ("tide", "inside"),
]

ADJ_MAP = {
    "sad":     ["hollow", "quiet", "fading", "grey", "cold", "silent", "broken"],
    "happy":   ["golden", "warm", "bright", "open", "glowing", "soft", "clear"],
    "neutral": ["distant", "shifting", "endless", "still", "winding", "deep", "pale"],
}

NOUN_MAP = {
    "sad":     ["dark", "rain", "winter", "silence", "shadows", "fog", "hours"],
    "happy":   ["light", "morning", "summer", "sunrise", "wind", "road", "dream"],
    "neutral": ["night", "tide", "clock", "echo", "sky", "sea", "shore"],
}


def extract_fragment_phrases(fragments: list, n: int = 3) -> list:
    """Pull short evocative phrases from retrieved lyric fragments."""
    phrases = []
    for frag in fragments[:3]:
        words = frag["text"].split()
        for i in range(0, min(len(words) - 3, 20), 4):
            chunk = " ".join(words[i:i+4]).strip(",.;\"'")
            if len(chunk) > 8:
                phrases.append(chunk)
    return phrases[:n]


def smart_template_generate(vibe: str, fragments: list) -> str:
    """
    RAG-informed verse generator. Uses retrieved phrases as raw material
    woven into a structured verse — demonstrates the RAG pipeline even
    without an LLM.
    """
    vibe_lower = vibe.lower()
    if any(w in vibe_lower for w in ["sad","melanchol","lonely","dark","lost","winter","rain"]):
        mood = "sad"
    elif any(w in vibe_lower for w in ["happy","joy","bright","summer","warm","upbeat","hopeful"]):
        mood = "happy"
    else:
        mood = "neutral"

    adjs  = ADJ_MAP[mood]
    nouns = NOUN_MAP[mood]
    adj1, adj2   = random.sample(adjs, 2)
    noun1, noun2 = random.sample(nouns, 2)
    rhyme        = random.choice(RHYME_PAIRS)
    frag_phrases = extract_fragment_phrases(fragments)

    if frag_phrases:
        line1 = frag_phrases[0].capitalize()
        line2 = f"The {adj1} {noun1} won't let me go"
        line3 = (frag_phrases[1].capitalize()
                 if len(frag_phrases) > 1
                 else f"I found my {rhyme[0]} underneath the {noun2}")
        line4 = f"And everything I {random.choice(['know','feel','hold','need'])} tells me {rhyme[1]}"
        if len(frag_phrases) > 2:
            return f"{line1}\n{line2}\n{line3}\n{line4}\n{frag_phrases[2].capitalize()}"
    else:
        line1 = f"There's a {adj1} {noun1} calling out my name"
        line2 = f"A {adj2} reminder, nothing stays the {rhyme[0]}"
        line3 = f"I walk the {noun2} through the {adj1} of night"
        line4 = f"And somehow find the {rhyme[1]} to carry on"

    return f"{line1}\n{line2}\n{line3}\n{line4}"


# ─── Groq LLM Generation ──────────────────────────────────────────────────────

def groq_generate(vibe: str, fragments: list) -> str:
    """
    Generate verse using Groq API (Llama 3).
    Super fast, free, and extremely reliable compared to HF free tier.
    """
    import groq
    client = groq.Groq(api_key=GROQ_API_KEY)

    context = "\n".join(f'"{f["text"]}"' for f in fragments[:3])
    system_msg = "You are a creative songwriter. Write original, evocative song lyrics."
    user_msg   = (
        f"Using these lyrical excerpts as stylistic inspiration:\n{context}\n\n"
        f"Write ONE original verse (4-6 lines) for this vibe: '{vibe}'.\n"
        f"Output ONLY the verse lines, no explanations or titles."
    )

    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user",   "content": user_msg},
            ],
            temperature=0.85,
            max_tokens=180,
        )
        text = completion.choices[0].message.content.strip()
        if len(text) > 20:
            return text
        raise RuntimeError("Generated text too short.")
    except Exception as e:
        raise RuntimeError(f"Groq API error: {e}")


# ─── Main Generator Class ─────────────────────────────────────────────────────

class LyricGenerator:
    def __init__(self):
        self.retriever  = LyricRetriever()
        self._has_index = os.path.exists(
            os.path.join(ROOT_DIR, "models", "rag_lyrics", "vector_index", "embeddings.npy")
        )

    def generate(self, vibe: str, top_k: int = TOP_K) -> dict:
        """
        Full RAG generation pipeline.

        Returns:
            {
                "verse":     str,
                "sentiment": {"label": str, "polarity": float},
                "fragments": list,
                "used_llm":  bool,
            }
        """
        # 1. Retrieve lyric fragments
        if self._has_index:
            try:
                fragments = self.retriever.retrieve(vibe, top_k=top_k)
            except Exception:
                fragments = []
        else:
            fragments = []

        # 2. Generate verse
        used_llm = False
        if GROQ_API_KEY:
            try:
                verse    = groq_generate(vibe, fragments)
                used_llm = True
            except Exception as e:
                print(f"  ⚠  LLM unavailable ({e}). Using smart template fallback.")
                verse = smart_template_generate(vibe, fragments)
        else:
            verse = smart_template_generate(vibe, fragments)

        # 3. Sentiment
        sentiment = analyze_sentiment(verse)

        return {
            "verse":     verse,
            "sentiment": sentiment,
            "fragments": fragments,
            "used_llm":  used_llm,
        }


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HarmonyFlow Lyric Generator")
    parser.add_argument("--vibe", required=True, help="Vibe / style description")
    args = parser.parse_args()

    gen    = LyricGenerator()
    result = gen.generate(args.vibe)

    print(f"\n🎤 Generated Verse (sentiment: {result['sentiment']['label']}):\n")
    print("-" * 50)
    print(result["verse"])
    print("-" * 50)
    print(f"\nUsed LLM: {result['used_llm']}")

