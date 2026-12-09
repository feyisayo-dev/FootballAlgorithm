import os
import sys
import time
import datetime
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

from settings import DATA_DIR        # importing settings puts shared/ on sys.path
import sporty_data as S

BASE_URL = "https://www.football-data.co.uk/"

# The specific division codes dragging down the algorithm's ROI
TOXIC_LEAGUES = ["_F2.csv", "_SP2.csv", "_I2.csv", "_G1.csv"]

LEAGUE_FOLDERS = {
    "englandm.php": "England", "scotlandm.php": "Scotland", "germanym.php": "Germany",
    "italym.php": "Italy", "spainm.php": "Spain", "francem.php": "France",
    "netherlandsm.php": "Netherlands", "belgiumm.php": "Belgium", "portugalm.php": "Portugal",
    "turkeym.php": "Turkey", "greecem.php": "Greece", "Argentina.php": "Argentina",
    "Austria.php": "Austria", "Brazil.php": "Brazil", "China.php": "China",
    "Denmark.php": "Denmark", "Finland.php": "Finland", "Ireland.php": "Ireland",
    "Japan.php": "Japan", "Mexico.php": "Mexico", "Norway.php": "Norway",
    "Poland.php": "Poland", "Romania.php": "Romania", "Russia.php": "Russia",
    "Sweden.php": "Sweden", "Switzerland.php": "Switzerland", "USA.php": "USA",
}

def _current_season_code() -> str:
    """football-data.co.uk season code: July or later starts the new season."""
    today = datetime.date.today()
    start_year = today.year if today.month >= 7 else today.year - 1
    return f"{str(start_year)[2:]}{str(start_year + 1)[2:]}"

def download_csvs(force: bool = False, min_interval_h: float = S.LEAGUE_REFRESH_HOURS):
    # The CSVs live in shared/leagues_data, so one refresh per day serves every version.
    status = S.leagues_status(DATA_DIR, min_interval_h)
    if status["fresh"] and not force:
        print(f"↩️  Shared league CSVs are fresh ({status['reason']}): {DATA_DIR}")
        return
    print(f"🌐 Refreshing shared league CSVs: {status['reason']} -> {DATA_DIR}")

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})

    current_season = _current_season_code()
    print(f"🚀 Starting scrape of football-data.co.uk... (current season code: {current_season})")

    total_downloaded, total_refreshed, total_skipped_toxic = 0, 0, 0

    for page, folder_name in LEAGUE_FOLDERS.items():
        page_url = urljoin(BASE_URL, page)
        folder_path = os.path.join(DATA_DIR, folder_name)
        os.makedirs(folder_path, exist_ok=True)

        print(f"\n📂 Scanning {folder_name} -> {page_url}")
        try:
            response = session.get(page_url, timeout=10)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            print(f"  ❌ Failed to load {page}: {e}")
            continue

        soup = BeautifulSoup(response.text, "html.parser")
        csv_links = [link.get("href") for link in soup.find_all("a")
                     if link.get("href") and link.get("href").lower().endswith(".csv")]
        
        if not csv_links:
            print("  ⚠️ No CSV files found on this page.")
            continue

        for href in csv_links:
            file_url = urljoin(BASE_URL, href)
            parts = href.split('/')
            if len(parts) >= 3:
                season_code, safe_filename = parts[-2], f"{parts[-2]}_{parts[-1]}"
            else:
                season_code, safe_filename = None, href.replace('/', '_')

            # --- TOXIC LEAGUE FILTER ---
            if any(safe_filename.endswith(toxic_code) for toxic_code in TOXIC_LEAGUES):
                print(f"  🚫 Ignored Toxic Data: {safe_filename}")
                total_skipped_toxic += 1
                
                # If an old toxic file already exists on disk, delete it
                file_path = os.path.join(folder_path, safe_filename)
                if os.path.exists(file_path):
                    os.remove(file_path)
                continue

            file_path = os.path.join(folder_path, safe_filename)
            is_current_season = (season_code == current_season)

            if os.path.exists(file_path) and not is_current_season:
                print(f"  ⏭️ Skipping {safe_filename} (completed season, already have it)")
                continue

            try:
                csv_response = session.get(file_url, timeout=15)
                csv_response.raise_for_status()
                with open(file_path, "wb") as f:
                    f.write(csv_response.content)

                if is_current_season:
                    print(f"  🔄 Refreshed: {safe_filename} (current season)")
                    total_refreshed += 1
                else:
                    print(f"  ✅ Downloaded: {safe_filename}")
                    total_downloaded += 1
                time.sleep(0.2)
            except requests.exceptions.RequestException as e:
                print(f"  ❌ Failed to download {file_url}: {e}")

    print(f"\n🏁 Scrape Complete! {total_downloaded} new historical files, "
          f"{total_refreshed} current-season files refreshed.")
    print(f"🛡️ Blocked {total_skipped_toxic} toxic league files from polluting the dataset.")
    # Only stamp the shared folder if something actually arrived, so a network failure does
    # not make the data look fresh for the next 20 hours.
    if total_downloaded + total_refreshed > 0:
        S.mark_leagues_refreshed(DATA_DIR)
    else:
        print("⚠️  nothing was downloaded - leaving the shared refresh stamp alone")

if __name__ == "__main__":
    download_csvs(force="--force" in sys.argv)