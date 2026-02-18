from pykrx import stock
import FinanceDataReader as fdr
import yfinance as yf
from datetime import datetime

start = "20210101"
end = "20240101"

print("--- Testing pykrx (1001) ---")
try:
    df = stock.get_index_ohlcv(start, end, "1001")
    print("Columns:", df.columns)
    print(df.head())
except Exception as e:
    print("pykrx error:", e)

print("\n--- Testing FDR (KS11) ---")
try:
    df = fdr.DataReader("KS11", "2024-01-01", "2024-01-10")
    print(df.head())
except Exception as e:
    print("FDR error:", e)

print("\n--- Testing yfinance (^KS11) ---")
try:
    df = yf.download("^KS11", start="2024-01-01", end="2024-01-10", progress=False)
    print(df.head())
except Exception as e:
    print("yfinance error:", e)
