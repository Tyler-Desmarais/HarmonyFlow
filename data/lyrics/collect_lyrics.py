"""
collect_lyrics.py — Downloads lyrics from multiple artists via the Genius API.
Saves one JSON file per artist in data/lyrics/.

Run: python data/lyrics/collect_lyrics.py
"""

import lyricsgenius
import os
import json
from dotenv import load_dotenv

load_dotenv()

GENIUS_TOKEN = os.getenv("GENIUS_ACCESS_TOKEN")

# ─── Artist list — diverse genres for rich RAG retrieval ──────────────────────
# Format: (Artist Name, max songs, genre tag)
ARTISTS = [
    # Pop / Indie Pop
    ("Billie Eilish",       10, "pop"),
    ("Taylor Swift",        10, "pop"),
    ("Olivia Rodrigo",      8,  "pop"),
    ("Harry Styles",        8,  "pop"),

    # Rock / Alternative
    ("The Beatles",         10, "rock"),
    ("Radiohead",           8,  "alternative"),
    ("Arctic Monkeys",      8,  "indie rock"),
    ("Nirvana",             8,  "grunge"),

    # R&B / Soul
    ("Frank Ocean",         8,  "rnb"),
    ("SZA",                 8,  "rnb"),

    # Folk / Acoustic
    ("Phoebe Bridgers",     8,  "folk"),
    ("Sufjan Stevens",      8,  "folk"),
    ("Bon Iver",            8,  "folk"),

    # Hip-Hop / Rap
    ("Kendrick Lamar",      8,  "hiphop"),
    ("Tyler the Creator",   8,  "hiphop"),

    # Country
    ("Johnny Cash",         8,  "country"),

    # Classic / Timeless
    ("Fleetwood Mac",       8,  "classic rock"),
    ("David Bowie",         8,  "classic rock"),
]

OUTPUT_DIR = os.path.join("data", "lyrics")


def download_artist(genius, name: str, max_songs: int) -> bool:
    print(f"\n  🎤 Fetching: {name} ({max_songs} songs)…")
    try:
        artist = genius.search_artist(name, max_songs=max_songs, sort="popularity")
        if not artist:
            print(f"  ⚠  Not found: {name}")
            return False

        filename  = f"{name.replace(' ', '_')}.json"
        full_path = os.path.join(OUTPUT_DIR, filename)
        artist.save_lyrics(full_path)
        print(f"  ✓  Saved {len(artist.songs)} songs → {full_path}")
        return True
    except Exception as e:
        print(f"  ✗  Error for {name}: {e}")
        return False


def main():
    print("\n" + "=" * 55)
    print("  HarmonyFlow — Multi-Artist Lyrics Collector")
    print("=" * 55)

    if not GENIUS_TOKEN:
        print("✗ GENIUS_ACCESS_TOKEN not set in .env")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    genius = lyricsgenius.Genius(GENIUS_TOKEN)
    genius.verbose          = False
    genius.remove_section_headers = True
    genius.skip_non_songs   = True
    genius.excluded_terms   = ["(Remix)", "(Live)", "Instrumental", "Skit", "(Demo)"]

    success = 0
    for name, max_songs, genre in ARTISTS:
        # Skip if file already exists (resume-safe)
        out_file = os.path.join(OUTPUT_DIR, f"{name.replace(' ', '_')}.json")
        if os.path.exists(out_file):
            print(f"\n  ⏩ Already downloaded: {name}")
            success += 1
            continue

        if download_artist(genius, name, max_songs):
            success += 1

    print(f"\n✅ Done! Downloaded {success}/{len(ARTISTS)} artists.")
    print(f"   Next step:  python data\\preprocess.py")
    print(f"   Then:       python models\\rag_lyrics\\build_index.py")


if __name__ == "__main__":
    main()