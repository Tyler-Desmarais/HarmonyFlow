# HarmonyFlow — AI Songwriting Assistant

**Author:** Tyler Desmarais  
**Course:** SEG 4180

---

## Project Overview

HarmonyFlow is a creative co-pilot that helps musicians overcome writer's block. It combines two AI models:

1. **Lyrical Generation (RAG)** — Retrieves lyrical fragments from a vector database and uses a large language model (via the Groq API) to generate stylistically-grounded lyrics.
2. **Chord Prediction (LSTM)** — Predicts the next logical chord(s) in a progression using an LSTM trained on chord sequence data.

A FastAPI backend integrates both models and serves a browser-based frontend at `http://localhost:8000`.

---

## Prerequisites

- **Python 3.10+** — [python.org/downloads](https://www.python.org/downloads/)
- **Git** (to clone the repo)
- **API Keys** (free tiers are sufficient):
  - [Genius API token](https://genius.com/api-clients) — for lyric data collection
  - [Groq API key](https://console.groq.com) — for LLM-powered lyric generation

---

## Getting Started

### 1. Clone the Repository

```bash
git clone <repo-url>
cd HarmonyFlow
```

### 2. Configure Environment Variables

Create a `.env` file in the project root (copy the template below):

```
GENIUS_ACCESS_TOKEN=your_genius_token_here
GROQ_API_KEY=your_groq_key_here
```

> Both keys are available for free. The Groq key is required to run the app. The Genius key is only needed to re-collect the lyric dataset.

### 3. First-Time Setup

Run the setup script to create the virtual environment and install all dependencies:

```bat
setup.bat
```

This will:
- Create a `.venv` virtual environment
- Install all packages from `requirements.txt`
- Download required NLP corpora (TextBlob)

**If you prefer to set up manually:**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python -m textblob.download_corpora
```

### 4. Build the Data & Models (First Time Only)

These steps only need to be run once to prepare the training data and trained model files.

```bash
# Activate the virtual environment first
.venv\Scripts\activate

# (Optional) Re-collect lyrics from Genius — pre-collected data is included
python data\lyrics\collect_lyrics.py

# Generate the chord dataset and preprocess it
python data\chords\chord_dataset.py
python data\preprocess.py

# Train the LSTM chord model (~5–10 minutes)
python models\lstm_chords\train.py

# Build the lyric vector index (RAG)
python models\rag_lyrics\build_index.py
```

> **Note:** Pre-processed data and a trained model checkpoint are included in the repo, so you can skip to Step 5 if you just want to run the demo.

### 5. Run the Application

```bat
run.bat
```

Or manually:

```bash
.venv\Scripts\activate
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Once you see `Application startup complete`, open your browser to:

**[http://localhost:8000](http://localhost:8000)**

Press `Ctrl+C` to stop the server.

---

## Project Structure

```
HarmonyFlow/
├── api/
│   ├── app.py               # FastAPI application entry point
│   └── routes.py            # API endpoints (lyrics, chords)
├── data/
│   ├── lyrics/              # Lyric collection & raw data
│   └── chords/              # Chord dataset generation & preprocessing
├── frontend/
│   ├── index.html           # Single-page web interface
│   └── style.css            # Styling
├── models/
│   ├── rag_lyrics/          # Vector index + retrieval logic
│   └── lstm_chords/         # LSTM training & inference
├── notebooks/               # EDA and experimentation notebooks
├── requirements.txt         # Python dependencies
├── setup.bat                # One-time environment setup (Windows)
├── run.bat                  # Start the server (Windows)
└── .env                     # API keys (not committed to git)
```

---

## Architecture Overview

```
User Input (mood / theme / seed chord)
        │
        ▼
  ┌─────────────┐        ┌──────────────────┐
  │  RAG Lyrics │──────▶ │  Groq LLM (cloud)│
  │  (ChromaDB) │        │  llama-3.3-70b   │
  └─────────────┘        └──────────────────┘
        │                         │
        └──────────┬──────────────┘
                   ▼
         Generated Lyric Suggestion
                   │
         Sentiment Analysis (TextBlob)
                   │
                   ▼
         ┌─────────────────┐
         │  LSTM Chord     │
         │  Predictor      │  ◀── Seed Chord
         └─────────────────┘
                   │
                   ▼
         Chord Progression Suggestion
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| API Framework | FastAPI + Uvicorn |
| LLM | Groq API (Llama 3.3 70B) |
| Vector DB | ChromaDB (local) |
| Embeddings | `sentence-transformers` |
| Chord Model | PyTorch LSTM |
| Sentiment | TextBlob |
| Frontend | HTML / CSS / Vanilla JS |

