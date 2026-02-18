
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

def test_fetch():
    tickers = [기ㅗ
        {'symbol': 'AAPL', 'name': 'Apple', 'source': 'YF'},
        {'symbol': 'TLT', 'name': 'US Bond 20Y', 'source': 'YF'}
    ]
    start_date = datetime.now() - timedelta(days=365)
    end_date = datetime.now()
    
    data = pd.DataFrame()
    
    print(f"Fetching from {start_date.date()} to {end_date.date()}")
    
    import time
    for t in tickers:
        symbol = t['symbol']
        name = t['name']
        print(f"\n--- Fetching {name} ({symbol}) ---")
        time.sleep(2) # be nice
        
        try:
            df = yf.download(symbol, start=start_date, end=end_date, progress=False)
            print(f"Shape: {df.shape}")
            print("Columns:", df.columns)
            print("Head:\n", df.head(2))
            
            fetched_series = None
            if not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    print("Detected MultiIndex columns")
                    # Handle MultiIndex: ('Adj Close', 'AAPL') or just 'Adj Close' if single?
                    # yf.download with single ticker often returns MultiIndex if auto_adjust=False? 
                    # actually strictly yf 0.2+ returns MultiIndex if not flattened?
                    if 'Adj Close' in df.columns:
                        try:
                            fetched_series = df['Adj Close'][symbol]
                        except KeyError:
                            print(f"KeyError accessing ['Adj Close']['{symbol}']")
                            # It might be that columns are just 'Adj Close' without level 1 if single ticker?
                            # Let's check columns levels
                            if df.columns.nlevels == 1:
                                fetched_series = df['Adj Close']
                            else:
                                print(f"MultiIndex levels: {df.columns.nlevels}")
                                print(df.columns)
                else:
                    print("Detected SingleIndex columns")
                    fetched_series = df['Adj Close'] if 'Adj Close' in df else df['Close']
            
            if fetched_series is not None:
                print(f"Series length: {len(fetched_series)}")
                # Check for TZ awareness
                print(f"Timezone: {fetched_series.index.tz}")
                
                # Align timezones? 
                # If one is TZ-aware and other is not, concating might fail or warn.
                if fetched_series.index.tz is not None:
                    fetched_series.index = fetched_series.index.tz_localize(None)
                    print("Removed Timezone")

                data[name] = fetched_series
            else:
                print("Failed to extract series")
                
        except Exception as e:
            print(f"Error: {e}")

    print("\n--- Combined Data ---")
    print(data.head())
    print(f"Shape before dropna: {data.shape}")
    data_dropped = data.dropna()
    print(f"Shape after dropna: {data_dropped.shape}")
    
    if data_dropped.empty:
        print("RESULT: Empty DataFrame after dropna!")
    else:
        print("RESULT: Success")

if __name__ == "__main__":
    test_fetch()
