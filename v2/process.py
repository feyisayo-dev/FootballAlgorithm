import shlex
import subprocess
import sys

def run_script(script_name):
    command = shlex.split(script_name)
    print(f"\n==================================================")
    print(f"▶️ STARTING: {script_name}")
    print(f"==================================================")
    try:
        # sys.executable ensures the script runs in your current Python environment
        subprocess.run([sys.executable, *command], check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error encountered while running {script_name}. Stopping pipeline.")
        sys.exit(1)
    print(f"\n✅ {script_name} completed successfully.")

if __name__ == "__main__":
    # The exact execution order based on your workflow dependencies
    pipeline = [
        "league_data.py",   # 1. Download/refresh historical CSVs[cite: 2]
        "live_Scraper.py",  # 2. Scrape live SportyBet odds to live_sportybet_odds.csv[cite: 3]
        "mapping.py",       # 3. Map scraped team names to Elo JSON using LLM[cite: 4]
        "bet.py",            # 4. Generate features, run inference, and build Acca tickets[cite: 1]
        "groq_ticket_text.py"
    ]
    
    for script in pipeline:
        run_script(script)
        
    print("\n🎉 Full betting pipeline completed successfully!")