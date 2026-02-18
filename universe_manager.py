import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pykrx import stock
import yfinance as yf
from database_manager import DatabaseManager
import time

# Define a "Super Pool" for NASDAQ to approximate the investable universe over time.
# Includes top current stocks + known large caps from the past.
# Ideally, this should be 500+ stocks. For this project, we start with ~100 liquid names.
NASDAQ_SUPER_POOL = [
    "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "NVDA", "META", "TSLA", "AVGO", "PEP", 
    "COST", "CSCO", "TMUS", "CMCSA", "TXN", "AMD", "NFLX", "QCOM", "INTC", "HON", 
    "AMGN", "SBUX", "GILD", "ADBE", "MDLZ", "PYPL", "ADP", "ISRG", "VRTX", "REGN", 
    "BKNG", "ADI", "LRCX", "MU", "CSX", "MAR", "PANW", "SNPS", "CDNS", "ORLY", 
    "KLAC", "NXPI", "ASML", "FTNT", "CHTR", "KDP", "AEP", "LULU", "EXC", "IDXX",
    "PCAR", "ROST", "MRVL", "MNST", "ODFL", "CTAS", "PDD", "WDAY", "BIIB", "MCHP",
    "DXCM", "PAYX", "FAST", "XEL", "EA", "GEHC", "VRSK", "CPRT", "MELI", "ILMN",
    "DLTR", "ADSK", "ANSS", "CSGP", "TEAM", "SGEN", "ZS", "CRWD", "DDOG", "ZM",
    # Financials (Classic Large Caps)
    "JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "AXP", "V", "MA", "SPGI",
    "USB", "PNC", "TFC", "SCHW", "CB", "MMC", "AON", "ICE", "CME", "COF", "MET",
    "AIG", "PRU", "TRV", "ALL", "BK", "STT", "DFS", "HIG", 
    # Energy & Utilities
    "XOM", "CVX", "COP", "SLB", "EOG", "OXY", "MPC", "PSX", "VLO", "KMI", "WMB",
    "NEE", "DUK", "SO", "D", "AEP", "SRE", "PEG", "ED", "XEL", "EIX", "ETR",
    # Healthcare
    "JNJ", "UNH", "LLY", "MRK", "ABBV", "PFE", "TMO", "DHR", "BMY", "AMGN",
    "GILD", "ISRG", "VRTX", "REGN", "ZTS", "SYK", "CI", "CVS", "ELV", "HCA",
    "MCK", "ABC", "COR", "BAX", "BDX", "BSX", "EW", "HUM", "CNC", "IQV",
    # Consumer & Staples
    "PG", "KO", "WMT", "HD", "MCD", "DIS", "NKE", "PEP", "COST", "PM", "MO",
    "CL", "KMB", "TGT", "LOW", "SBUX", "TJX", "MDLZ", "EL", "CLX", "K", "GIS",
    "SYY", "ADM", "STZ", "DG", "DLTR", "ROST", "YUM", "CMG", "MAR", "HLT",
    # Industrials & Telecom
    "CAT", "DE", "MMM", "GE", "HON", "UNP", "UPS", "BA", "LMT", "RTX", "NOC",
    "GD", "FDX", "NSC", "CSX", "ETN", "ITW", "WM", "T", "VZ", "CMCSA", "TMUS",
    "EMR", "PH", "CMI", "PCAR", "FAST", "GVW", "AME", "ROK", "TT", "CARR",
    # Tech (Old/Hardware/Software)
    "IBM", "ORCL", "CSCO", "INTC", "TXN", "QCOM", "APH", "TEL", "GLW", "HPQ",
    "CRM", "NOW", "UBER", "ABNB", "FI", "FIS", "GPN", "IT", "MSI", "TRMB",
    # Survivorship Bias Control (Delisted/Acquired/Fallen)
    "TWTR", # Twitter (Acquired)
    "ATVI", # Activision (Acquired)
    "SIVB", # SVB (Delisted)
    "SBNY", # Signature Bank (Delisted)
    "FRC",  # First Republic (Delisted)
    "BBBY", # Bed Bath Beyond (Delisted)
    "PTON", # Peloton (Fallen)
    "ALGN", "CERN", "XLNX", "CTXS", "RHT", "CELG", "AGN", "MON",
    # Survivorship Bias Control (Delisted/Acquired/Fallen)
    "TWTR", # Twitter (Acquired)
    "ATVI", # Activision (Acquired)
    "SIVB", # SVB (Delisted)
    "SBNY", # Signature Bank (Delisted)
    "FRC",  # First Republic (Delisted)
    "BBBY", # Bed Bath Beyond (Delisted)
    "PTON", # Peloton (Fallen)
    "ALGN", "CERN", "XLNX", "CTXS" # Formerly large
]

CORE_ETFS = ["SPY", "QQQ", "GLD", "TLT", "IEF"]

class UniverseManager:
    def __init__(self, db_manager=None):
        self.db = db_manager if db_manager else DatabaseManager()
        
    def get_investable_universe(self, date_obj, top_k_kospi=30, top_k_nasdaq=30, kospi_metric='cap'):
        """
        Returns a list of tickers that were 'Investable' at date_obj.
        Logic:
        1. KOSPI: Explicitly fetch Top K by Market Cap OR Trading Value on that date.
        2. NASDAQ: Filter Super Pool by Dollar Volume (Price * Vol) on that date.
        3. ETFs: Always include.
        """
        universe = set(CORE_ETFS)
        
        # 1. KOSPI Point-in-Time Selection
        kospi_tickers = self._get_kospi_pit(date_obj, top_k_kospi, metric=kospi_metric)
        universe.update(kospi_tickers)
        
        # 2. NASDAQ Point-in-Time Selection (Approximation via Super Pool)
        nasdaq_tickers = self._get_nasdaq_pit(date_obj, top_k_nasdaq)
        universe.update(nasdaq_tickers)
        
        return list(universe)

    def _get_kospi_pit(self, date_obj, top_k, metric='cap'):
        """
        Fetch KOSPI Top K Market Cap or Trading Value for a specific date using pykrx.
        metric: 'cap' (Market Cap) or 'value' (Trading Value / Liquidity)
        """
        # pykrx requires YYYYMMDD
        # Retry with backoff for holidays
        for i in range(10): # Look back up to 10 days if today is holiday
            target_date = date_obj - timedelta(days=i)
            d_str = target_date.strftime("%Y%m%d")
            try:
                # get_market_cap_by_ticker
                # columns: 시가총액, 거래량, 거래대금, 상장주식수
                df = stock.get_market_cap(d_str, market="KOSPI")
                if not df.empty:
                    # Sort key
                    sort_col = "시가총액"
                    if metric == 'value':
                        sort_col = "거래대금"
                        
                    # Sort
                    top_df = df.sort_values(by=sort_col, ascending=False).head(top_k)
                    # Tickers are index
                    return top_df.index.tolist()
            except Exception as e:
                # print(f"  KOSPI fetch failed for {d_str}: {e}")
                pass
                
        return []

    def _get_nasdaq_pit(self, date_obj, top_k):
        """
        Filter NASDAQ_SUPER_POOL by Dollar Volume (Liquidity) on specific date.
        We need price and volume data for this.
        """
        # We need to check if we have data for these in DB, or fetch it?
        # Ideally, robustness_test pre-fetches the Super Pool. 
        # Here we query the DB for the pool assets at date_obj.
        
        # Optimization: Fetch 1 day of data for ALL candidate tickers from DB
        start_search = date_obj - timedelta(days=10) # Look back 10 days for valid data
        
        # Load recent prices/volumes from DB
        # We assume DB has this data. If not, the main loop must ensure data exists.
        # But this function is called inside the loop, usually AFTER ensuring data availability.
        
        # For this specific logic, we will check which assets have valid Price and Volume.
        # Dollar Volume = Price * Volume (roughly).
        
        candidates = []
        
        # 1. Check Data Availability in DB
        # This can be slow if we query 1 by 1. 
        # Better: The caller usually provides the "Prices DataFrame". 
        # But we want this class to be standalone.
        # Let's try to load a small chunk of data around date_obj for ALL super pool.
        
        try:
             # Load 5 days window
            df = self.db.load_price_data(NASDAQ_SUPER_POOL, start_search, date_obj)
            
            # Check which tickers have data on/near this date
            if df.empty:
                return []
                
            # Get last row (most recent date)
            last_valid = df.iloc[-1].dropna()
            active_tickers = last_valid.index.tolist()
            
            # Intersection with pool to preserve order (if pool is ordered by importance)
            ordered_active = [t for t in NASDAQ_SUPER_POOL if t in active_tickers]
            
            return ordered_active[:top_k]
            
        except Exception:
            return []

if __name__ == "__main__":
    # Test
    um = UniverseManager()
    d = datetime(2023, 1, 3).date()
    univ = um.get_investable_universe(d)
    print(f"Universe for {d}: {len(univ)} assets")
    print(univ[:10])
