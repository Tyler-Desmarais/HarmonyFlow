@echo off
REM HarmonyFlow Setup Script
REM Run this once to create your virtual environment and install all dependencies.

echo.
echo ============================================
echo  HarmonyFlow ^| First-time Setup
echo ============================================
echo.

REM Check Python
python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo ERROR: Python not found. Please install Python 3.10+ from python.org
    pause
    exit /b 1
)

REM Create venv if it doesn't exist
IF NOT EXIST ".venv" (
    echo [1/5] Creating virtual environment...
    python -m venv .venv
) ELSE (
    echo [1/5] Virtual environment already exists.
)

REM Activate
echo [2/5] Activating virtual environment...
call .venv\Scripts\activate.bat

REM Upgrade pip
echo [3/5] Upgrading pip...
python -m pip install --upgrade pip --quiet

REM Install dependencies
echo [4/5] Installing dependencies (this may take a few minutes)...
pip install -r requirements.txt

REM TextBlob corpus
echo [5/5] Downloading TextBlob corpora...
python -m textblob.download_corpora quiet

echo.
echo ============================================
echo  NEXT STEPS:
echo ============================================
echo.
echo  1. Add your API tokens to .env:
echo     GENIUS_ACCESS_TOKEN=...  (already set)
echo     HF_API_TOKEN=...         (get free at huggingface.co/settings/tokens)
echo.
echo  2. Collect lyrics data:
echo     python data\lyrics\collect_lyrics.py
echo.
echo  3. Generate chord dataset and preprocess:
echo     python data\chords\chord_dataset.py
echo     python data\preprocess.py
echo.
echo  4. Train the LSTM model (~5-10 min):
echo     python models\lstm_chords\train.py
echo.
echo  5. Build the lyric vector index:
echo     python models\rag_lyrics\build_index.py
echo.
echo  6. Start the server:
echo     run.bat
echo.
pause
