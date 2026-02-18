import FinanceDataReader as fdr
import pandas as pd

try:
    print("Testing FinanceDataReader for SPY...")
    spy_raw = fdr.DataReader('SPY', '2023-01-01', '2023-01-10')
    
    if spy_raw.empty:
        print("SPY Download Empty with FDR!")
    else:
        print("SPY Download Success with FDR!")
        print("Columns:", spy_raw.columns)
        print("Index:", spy_raw.index)
        print("\nHead:\n", spy_raw.head())
            
except Exception as e:
    print(f"Critical Error: {e}")
