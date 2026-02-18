import yfinance as yf
import pandas as pd

try:
    print(f"Pandas version: {pd.__version__}")
    print(f"yfinance version: {yf.__version__}")
    
    # Check SPY download
    print("\n--- Downloading SPY ---")
    spy = yf.download("SPY", start="2023-01-01", end="2023-01-10", progress=False)
    
    if spy.empty:
        print("SPY Download Empty!")
    else:
        print("SPY Download Success!")
        print("Columns:", spy.columns)
        print("Index:", spy.index)
        print("\nHead:\n", spy.head())
        
        # Check column access
        if isinstance(spy.columns, pd.MultiIndex):
            print("\nMultiIndex detected.")
            try:
                ac = spy['Adj Close']
                print("Accessed spy['Adj Close']:\n", ac.head())
                if isinstance(ac, pd.DataFrame):
                    print("It is a DataFrame.")
                    if 'SPY' in ac.columns:
                        print("Accessed spy['Adj Close']['SPY']:\n", ac['SPY'].head())
            except Exception as e:
                print(f"Access error: {e}")
        else:
            print("\nSingle Index detected.")
            
except Exception as e:
    print(f"Critical Error: {e}")
