import lyricsgenius
import os
from dotenv import load_dotenv # Import the new library

# Load secrets from the .env file
load_dotenv()

# --- CONFIGURATION ---
# Now we get the token securely from the environment
GENIUS_TOKEN = os.getenv("GENIUS_ACCESS_TOKEN")
ARTIST_NAME = "Billie Eilish"
MAX_SONGS = 10
# ---------------------

def download_data():
    # 1. Initialize Genius
    print("Connecting to Genius API...")
    genius = lyricsgenius.Genius(GENIUS_TOKEN)

    # Configure cleanup settings (removes "Live", "Remix", etc.)
    genius.verbose = True
    genius.remove_section_headers = True
    genius.skip_non_songs = True
    genius.excluded_terms = ["(Remix)", "(Live)", "Instrumental", "Skit"]

    # 2. Search for the artist
    print(f"Searching for top {MAX_SONGS} songs by {ARTIST_NAME}...")
    artist = genius.search_artist(ARTIST_NAME, max_songs=MAX_SONGS, sort="popularity")

    # 3. Save the data
    if artist:
        output_folder = os.path.join("data", "lyrics")
        # Ensure folder exists just in case
        os.makedirs(output_folder, exist_ok=True)

        filename = f"{ARTIST_NAME.replace(' ', '_')}.json"
        full_path = os.path.join(output_folder, filename)

        artist.save_lyrics(full_path)
        print(f"SUCCESS: Saved data to {full_path}")
    else:
        print("ERROR: Artist not found. Check your spelling or API token.")

if __name__ == "__main__":
    download_data()