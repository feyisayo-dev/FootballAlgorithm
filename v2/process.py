import shlex
import subprocess
import sys


def run_script(script_name):
    command = shlex.split(script_name)
    print("\n==================================================")
    print(f"▶️ STARTING: {script_name}")
    print("==================================================")
    try:
        # sys.executable ensures the script runs in your current Python environment
        subprocess.run([sys.executable, *command], check=True)
    except subprocess.CalledProcessError:
        print(f"\n❌ Error encountered while running {script_name}. Stopping pipeline.")
        sys.exit(1)
    print(f"\n✅ {script_name} completed successfully.")


if __name__ == "__main__":
    # Execution order, based on each step's dependencies
    pipeline = [
        "league_data.py",       # 1. Download/refresh historical CSVs
        "live_Scraper.py",      # 2. Scrape live SportyBet odds to live_sportybet_odds.csv
        "mapping.py",           # 3. Map scraped team names to Elo JSON using LLM
        "bet.py",               # 4. Generate features, run inference, and build Acca tickets
        "groq_ticket_text.py",  # 5. Turn the audited tickets into a WhatsApp message
    ]

    for script in pipeline:
        run_script(script)

    print("\n🎉 Full betting pipeline completed successfully!")
