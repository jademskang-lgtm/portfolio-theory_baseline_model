
import FinanceDataReader as fdr
import pandas as pd
from datetime import datetime, timedelta

def test():
    print("Testing FinanceDataReader (fdr) connectivity for SPY...")
    try:
        data = fdr.DataReader("SPY", start=datetime.now()-timedelta(days=5), end=datetime.now())
        print("Download finished.")
        if data.empty:
            print("RESULT: Empty DataFrame.")
        else:
            print(f"RESULT: Success. Shape: {data.shape}")
            print(data.head())
    except Exception as e:
        print(f"RESULT: Exception: {e}")

if __name__ == "__main__":
    test()
