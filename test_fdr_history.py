
import FinanceDataReader as fdr
import pandas as pd

print("Testing KOSPI Historical Listing...")
try:
    # Try getting listing for 2016-01-01
    df_kr = fdr.StockListing('KOSPI') # Current to check columns
    print("Current KOSPI Columns:", df_kr.columns.tolist())
    
    # KRX often supports date?
    # Note: fdr.StockListing('KRX') often doesn't take date in standard call, 
    # but let's check if the library installed allows it or if there is a 'KRX-DELISTING' etc.
    # Actually, fdr.StockListing('KRX') scrapes from KRX kind.krx.co.kr which has current info.
    # But strictly speaking, scraping historical market cap ranking is hard via standard simple libraries.
    
    # However, let's try to see if we can get Marcap for a specific date?
    # If not, we might be stuck.
    pass
except Exception as e:
    print(f"KOSPI Error: {e}")

print("\nTesting NASDAQ Historical Listing...")
try:
    df_us = fdr.StockListing('NASDAQ')
    print("NASDAQ Columns:", df_us.columns.tolist())
except Exception as e:
    print(f"NASDAQ Error: {e}")
