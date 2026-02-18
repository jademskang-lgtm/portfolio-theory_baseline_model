from database_manager import DatabaseManager
import pandas as pd

def verify():
    db = DatabaseManager()
    keys = ['universe_correlation', 'universe_covariance', 'universe_returns', 'universe_meta']
    
    print("Verifying DB Content:")
    for key in keys:
        val = db.load_precalc(key)
        if val:
            print(f"[{key}] Found. Length: {len(val)}")
        else:
            print(f"[{key}] NOT FOUND!")

if __name__ == "__main__":
    verify()
