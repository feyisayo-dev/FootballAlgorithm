import os
import pandas as pd

def audit_team_names():
    history_teams = set()
    data_dir = "./leagues_data"
    
    if os.path.exists(data_dir):
        for root, _, files in os.walk(data_dir):
            for fn in files:
                if fn.endswith(".csv"):
                    path = os.path.join(root, fn)
                    try:
                        df = pd.read_csv(path, encoding="latin-1", low_memory=False)
                        if "HomeTeam" in df.columns and "AwayTeam" in df.columns:
                            history_teams.update(df["HomeTeam"].dropna().astype(str).unique())
                            history_teams.update(df["AwayTeam"].dropna().astype(str).unique())
                    except Exception:
                        continue
    
    print(f"Total unique historical teams found: {len(history_teams)}")
    
    live_path = "live_sportybet_odds.csv"
    if os.path.exists(live_path):
        live_df = pd.read_csv(live_path, encoding="latin-1")
        live_teams = set(live_df['home'].dropna().astype(str)) | set(live_df['away'].dropna().astype(str))
        
        print(f"Total unique live teams found: {len(live_teams)}")
        
        missing_teams = live_teams - history_teams
        print(f"\n❌ Unmatched Live Teams ({len(missing_teams)} found):")
        for t in sorted(missing_teams):
            print(f"  -> '{t}'")
            
        print(f"\n📋 Sample historical teams (first 20):")
        for t in sorted(list(history_teams))[:20]:
            print(f"  -> '{t}'")
    else:
        print(f"⚠️ '{live_path}' not found.")

if __name__ == "__main__":
    audit_team_names()