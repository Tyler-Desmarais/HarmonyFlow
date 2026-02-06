# Harmony Flow: A Hybrid RAG and Sequential ML Assistant for Songwriting

**Author:** Tyler Desmarais  
**Course:** SEG 4180  

## 📖 Project Overview
Harmony Flow is a creative co-pilot designed to help musicians overcome "writer's block." It combines two distinct AI models to assist with the songwriting process:
1.  **Lyrical Generation (RAG):** Suggests lyrics based on a specific "vibe" or artist style using Retrieval-Augmented Generation .
2.  **Chord Prediction (LSTM):** Predicts the next logical chord in a progression to ensure musical coherence .

The goal is to create a tool that grounds generation in existing songs, making the output feel authentic rather than randomized .

## 🏗️ Architecture
The system consists of three main components :

### 1. Lyrical Generation (RAG)
* **Goal:** Retrieve lyrical fragments to "prime" an LLM for stylistic text generation .
* **Method:** Uses a vector database (e.g., ChromaDB or Pinecone) to perform semantic search on a dataset of lyrics .

### 2. Sequential Chord Prediction (LSTM)
* **Goal:** Predict the most probable next chords in a sequence given an initial chord .
* **Method:** Treats chord progressions as a time-series classification problem using an LSTM or Transformer model trained on MIDI/Tab data .

### 3. Integration (FastAPI)
* **Goal:** Coordinate the two models and serve them via a web interface .
* **Logic:** The sentiment of the generated lyrics (e.g., "sad") will influence the "mode" of the chord generator (e.g., favoring minor keys) .

## 🛠️ Tech Stack
* **Language:** Python
* **API Framework:** FastAPI 
* **Vector Database:** ChromaDB or Pinecone 
* **Machine Learning:** PyTorch or TensorFlow (for LSTM/Transformer)
* **Frontend:** Simple web interface 

## Project Structure
```text
harmony-flow/
├── data/
│   ├── lyrics/          # Raw and processed lyric datasets
│   └── chords/          # MIDI or Tab data for chord training
├── models/
│   ├── rag_lyrics/      # Vector DB setup and retrieval logic
│   └── lstm_chords/     # LSTM model training and inference scripts
├── api/
│   ├── app.py           # Main FastAPI application
│   └── routes.py        # API endpoints
├── frontend/            # Simple HTML/JS or Streamlit interface
├── notebooks/           # Jupyter notebooks for EDA and testing
├── requirements.txt     # Python dependencies
└── README.md
