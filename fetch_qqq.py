import yfinance as yf
from database_manager import DatabaseManager
import pandas as pd
from datetime import datetime

def fetch_qqq():
    db = DatabaseManager()
    print("Fetching QQQ...")
    try:
        # Fetch full history to be safe
        df = yf.download("QQQ", start="2013-01-01", end=datetime.now().date(), progress=False)
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                series = df['Adj Close']['QQQ'] if 'Adj Close' in df else df['Close']['QQQ']
            else:
                series = df['Adj Close'] if 'Adj Close' in df else df['Close']
            
            # Convert series to generic 'Close'
            # If standard YF download of single ticker returns DataFrame with columns
            # We want just the series.
            
            db.save_price_data("QQQ", series)
            print("QQQ saved.")
        else:
            print("QQQ download returned empty.")
            
    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    fetch_qqq()
