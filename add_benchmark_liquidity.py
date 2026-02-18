import pandas as pd
from database_manager import DatabaseManager
import os

def add_benchmark():
    file_path = "ml_results/dynamic_backtest_liquidity.csv"
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"Reading {file_path}...")
    df = pd.read_csv(file_path)
    
    # Handle unlabeled index column
    if 'Unnamed: 0' in df.columns:
        df.rename(columns={'Unnamed: 0': 'date'}, inplace=True)
    
    # Check first column as date
    first_col = df.columns[0]
    try:
        df[first_col] = pd.to_datetime(df[first_col])
        df.set_index(first_col, inplace=True)
        df.index.name = 'date'
    except:
        print("Could not parse index as date.")
        return

    start_date = df.index.min().date()
    end_date = df.index.max().date()
    
    print(f"Fetching SPY from DB ({start_date} to {end_date})...")
    
    db = DatabaseManager()
    spy_df = db.load_price_data(["SPY"], start_date, end_date)
    
    if spy_df.empty:
        print("SPY data not found in DB.")
        return
        
    spy_close = spy_df['SPY']
        
    # Reindex to match backtest dates
    # We use reindex with ffill to match specific dates
    spy_aligned = spy_close.reindex(df.index, method='ffill')
    
    # Normalize to 1.0 at start
    if spy_aligned.dropna().empty:
         print("SPY data is empty after alignment.")
         return

    # Find first valid value
    first_valid_idx = spy_aligned.first_valid_index()
    base_val = spy_aligned.loc[first_valid_idx]
    
    spy_normalized = spy_aligned / base_val
    
    # Add to DF
    df['SPY Benchmark'] = spy_normalized
    
    # Save
    print("Saving updated CSV...")
    df.to_csv(file_path)
    print("Done.")

if __name__ == "__main__":
    add_benchmark()
