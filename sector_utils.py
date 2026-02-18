
NASDAQ_SECTOR_MAP = {
    "AAPL": "Information Technology", "MSFT": "Information Technology", "NVDA": "Information Technology", 
    "AVGO": "Information Technology", "CSCO": "Information Technology", "TXN": "Information Technology", 
    "AMD": "Information Technology", "QCOM": "Information Technology", "INTC": "Information Technology", 
    "ADBE": "Information Technology", "KLAC": "Information Technology", "ASML": "Information Technology", 
    "CRWD": "Information Technology", "MU": "Information Technology", "LRCX": "Information Technology", 
    "ADSK": "Information Technology", "PANW": "Information Technology", "SNPS": "Information Technology", 
    "CDNS": "Information Technology", "WDAY": "Information Technology",

    "GOOGL": "Communication Services", "META": "Communication Services", "NFLX": "Communication Services", 
    "TMUS": "Communication Services", "CMCSA": "Communication Services", "DIS": "Communication Services",

    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary", "HD": "Consumer Discretionary", 
    "MCD": "Consumer Discretionary", "NKE": "Consumer Discretionary", "SBUX": "Consumer Discretionary", 
    "BKNG": "Consumer Discretionary", "ABNB": "Consumer Discretionary", "LULU": "Consumer Discretionary", 
    "ORLY": "Consumer Discretionary",

    "PEP": "Consumer Staples", "COST": "Consumer Staples", "MDLZ": "Consumer Staples", "PG": "Consumer Staples", 
    "KO": "Consumer Staples", "MNST": "Consumer Staples", "WMT": "Consumer Staples",

    "UNH": "Health Care", "LLY": "Health Care", "JNJ": "Health Care", "MRK": "Health Care", 
    "ABBV": "Health Care", "AMGN": "Health Care", "GILD": "Health Care", "ISRG": "Health Care", 
    "VRTX": "Health Care", "REGN": "Health Care",

    "JPM": "Financials", "V": "Financials", "MA": "Financials", "BAC": "Financials", "WFC": "Financials", 
    "PYPL": "Financials", # Fintech often IT or Financials, GICS is Financials (sometimes IT in old classification) - sticking to Financials for V/MA/PYPL logic

    "HON": "Industrials", "UNP": "Industrials", "UPS": "Industrials", "CAT": "Industrials", 
    "RTX": "Industrials", "LMT": "Industrials", "CTAS": "Industrials", "ADP": "Industrials", 
    "PCAR": "Industrials", "CSX": "Industrials",

    "XOM": "Energy", "CVX": "Energy",

    "NEE": "Utilities", "SO": "Utilities", # Add if not in pool

    "AMT": "Real Estate", "VNQ": "Real Estate" # VNQ is ETF
}

# Add any missing from original pool
ORIGINAL_POOL = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO", "PEP", "COST", 
    "CSCO", "TMUS", "CMCSA", "TXN", "AMD", "NFLX", "QCOM", "INTC", "HON", "AMGN", 
    "SBUX", "GILD", "ADBE", "MDLZ", "PYPL", "ADP", "ISRG", "VRTX", "REGN", "BKNG", 
    "ABNB", "PANW", "SNPS", "CDNS", "KLAC", "ASML", "MELI", "CRWD", "MU", "LRCX",
    "MAR", "CSX", "ORLY", "MNST", "WDAY", "CTAS", "LULU", "ADSK", "PCAR", "LMT",
    "RTX", "UNH", "LLY", "JPM", "V", "MA", "PG", "KO", "DIS", "XOM", "CVX"
]

# Ensure mapping exists for all (using simple manual checking)
# MELI -> Cons Disc
NASDAQ_SECTOR_MAP["MELI"] = "Consumer Discretionary"
# MAR -> Cons Disc
NASDAQ_SECTOR_MAP["MAR"] = "Consumer Discretionary"

# Verify all covered?
for t in ORIGINAL_POOL:
    if t not in NASDAQ_SECTOR_MAP:
        # Default fallback or manual add
        if t == "LULU": NASDAQ_SECTOR_MAP[t] = "Consumer Discretionary"
        pass
        
def get_nasdaq_sector(ticker):
    return NASDAQ_SECTOR_MAP.get(ticker, "Unknown")
