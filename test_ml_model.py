import pandas as pd
import numpy as np
import ml_feature_engine as mle
import ml_model_engine as mme
from database_manager import DatabaseManager
import sector_utils as su
from datetime import datetime, timedelta

def test_model_pipeline():
    print("Initializing Database...")
    db = DatabaseManager()
    
    # 1. Load Data
    start_date = datetime(2015, 1, 1).date()
    end_date = datetime.now().date()
    tickers = ["AAPL", "MSFT", "NVDA", "JPM", "BAC", "PG", "KO", "XOM", "CVX", "TSLA"]
    
    print(f"Loading data for {tickers}...")
    pdf = db.load_price_data(tickers, start_date, end_date)
    
    if pdf.empty:
        print("No data found.")
        return
        
    # 2. Features
    print("Generating Features...")
    sector_map = {t: su.get_nasdaq_sector(t) for t in tickers}
    df = mle.prepare_ml_dataset(pdf, sector_map)
    
    if df.empty:
        print("Feature generation failed/empty.")
        return
        
    print(f"Features Generated: {df.shape}")
    
    # 3. Time Split Check
    # We need at least 3 years for the default train_window.
    # Start Date of features (after lag)
    feat_start = df['date'].min()
    feat_end = df['date'].max()
    print(f"Feature Date Range: {feat_start} to {feat_end}")
    
    days_avail = (feat_end - feat_start).days
    if days_avail < 365 * 3 + 60:
        print(f"Warning: Not enough data for default 3y window. Reducing window for test.")
        train_window = 1 # 1 year for test
    else:
        train_window = 3
        
    # 4. Run Walk-Forward
    print(f"Running Walk-Forward Training (Window={train_window}y)...")
    
    preds, imps = mme.train_walk_forward_ranking(df, train_window_years=train_window, test_window_months=6) # 6 months step for speed
    
    if preds.empty:
        print("No predictions generated.")
        return
        
    print("\n--- Prediction Results ---")
    print(preds.head())
    print(preds.tail())
    print(f"Total Predictions: {len(preds)}")
    
    print("\n--- Feature Importance (Top 5) ---")
    if not imps.empty:
        avg_imp = imps.groupby('feature')['importance'].mean().sort_values(ascending=False)
        print(avg_imp.head())
    else:
        print("No importance data.")

if __name__ == "__main__":
    test_model_pipeline()
