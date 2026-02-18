import yfinance as yf
from database_manager import DatabaseManager
import pandas as pd
from datetime import datetime, timedelta

import time

def fetch_macro_indicators(start_date, end_date):
    """
    Fetches VIX, TNX (10Y Yield), and IRX (13-week Yield) from Yahoo Finance
    and saves them to the database.
    Uses individual fetching with delay to avoid Rate Limits.
    """
    db = DatabaseManager()
    
    # Tickers
    tickers = ["^VIX", "^TNX", "^IRX"]
    
    print(f"Fetching Macro Data (Sequential): {tickers} from {start_date} to {end_date}...")
    
    for t in tickers:
        try:
            print(f"  Fetching {t}...")
            ticker_obj = yf.Ticker(t)
            # Use history() which is sometimes more robust than download()
            df = ticker_obj.history(start=start_date, end=end_date + timedelta(days=1), auto_adjust=True)
            
            if df.empty:
                print(f"    No data for {t}")
                continue
                
            # history() returns 'Close' which is adjusted if auto_adjust=True
            if 'Close' in df.columns:
                series = df['Close']
                db.save_price_data(t, series)
                print(f"    Saved {len(series)} records for {t}")
            else:
                 print(f"    'Close' column missing for {t}")
                 
            # Respectful delay
            time.sleep(2.5) 
            
        except Exception as e:
            print(f"    Error fetching {t}: {e}")
            time.sleep(5) # Longer sleep on error

if __name__ == "__main__":
    s = datetime(2014, 1, 1).date()
    e = datetime.now().date()
    fetch_macro_indicators(s, e)
