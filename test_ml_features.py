import pandas as pd
import numpy as np
import ml_feature_engine as mle
from database_manager import DatabaseManager
import sector_utils as su
from datetime import datetime, timedelta

def test_feature_generation():
    print("Initializing Database...")
    db = DatabaseManager()
    
    # 1. Load Data (Recent 5 years to be fast but meaningful)
    start_date = datetime(2020, 1, 1).date()
    end_date = datetime.now().date()
    
    # Get a mix of tickers: Tech, Consumer, Finance
    tickers = ["AAPL", "MSFT", "NVDA", "JPM", "BAC", "PG", "KO"]
    
    # Add some KOSPI if available
    # tickers.extend(["005930", "000660"]) 
    
    print(f"Loading data for {tickers}...")
    pdf = db.load_price_data(tickers, start_date, end_date)
    
    if pdf.empty:
        print("No data found in DB. Please ensure DB has data or run fetch first.")
        return
        
    # 2. Get Sector Map
    sector_map = {t: su.get_nasdaq_sector(t) for t in tickers}
    print(f"Sector Map: {sector_map}")
    
    # 3. Generate Features
    print("Running prepare_ml_dataset...")
    df = mle.prepare_ml_dataset(pdf, sector_map)
    
    if df.empty:
        print("Feature generation returned empty DataFrame.")
        return
        
    print(f"Generated DataFrame Shape: {df.shape}")
    print(df.head())
    print(df.tail())
    
    # 4. Verify Z-Scores
    # Group by Date, Sector and check mean/std
    # Note: Z-score of sample size < 2 is 0. 
    # With limited tickers, we might get 0s if only 1 per sector.
    
    print("\n--- Statistics Check ---")
    z_cols = [c for c in df.columns if 'z_sector_' in c]
    if z_cols:
        print("Z-Score Column Means (Should be close to 0):")
        print(df[z_cols].mean())
        print("Z-Score Column Stds (Should be close to 1):")
        print(df[z_cols].std())
        
    # Check Targets
    print("\n--- Target Check ---")
    print(df[['ticker', 'date', 'fwd_ret_60d', 'target_excess_return', 'target_rank']].tail(10))
    
    # Verify NaNs in Targets at the end
    last_date = df['date'].max()
    print(f"\nLast Date: {last_date}")
    last_rows = df[df['date'] == last_date]
    print("Last Day Rows (Target should be NaN):")
    print(last_rows[['ticker', 'fwd_ret_60d', 'target_excess_return']])

if __name__ == "__main__":
    test_feature_generation()
