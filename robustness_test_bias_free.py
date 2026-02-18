import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import concurrent.futures
import time

# Ensure we can import from parent/current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 3. Create a Mock Streamlit Interface to reuse existing logic
from unittest.mock import MagicMock
import streamlit as st

if not st.runtime.exists():
    st.set_page_config = MagicMock()
    st.title = MagicMock()
    st.header = MagicMock()
    st.subheader = MagicMock()
    st.write = MagicMock()
    st.pyplot = MagicMock()
    st.dataframe = MagicMock()
    st.columns = lambda x: [MagicMock() for _ in range(x)]
    st.sidebar = MagicMock()
    st.sidebar.header = MagicMock()
    st.sidebar.subheader = MagicMock()
    # Fix sidebar.columns
    st.sidebar.columns = lambda x: [MagicMock() for _ in range(x)]
    st.sidebar.text_input = MagicMock()
    st.sidebar.number_input = MagicMock()
    st.sidebar.multiselect = MagicMock()
    st.sidebar.checkbox = MagicMock()
    st.sidebar.date_input = MagicMock()
    st.error = MagicMock()
    st.warning = MagicMock()
    st.info = MagicMock()
    st.success = MagicMock()
    st.metric = MagicMock()
    st.markdown = MagicMock()
    st.tabs = lambda x: [MagicMock() for _ in range(len(x))]
    
    # Session State
    if 'data_period' not in st.session_state:
        st.session_state['data_period'] = 'Full History'

# Import App Logic
import portpolio_base_wep as app
import statistics_engine as stats
import asset_config

# Import PyKRX
try:
    from pykrx import stock
except ImportError:
    print("PyKRX not found. Please install: pip install pykrx")
    sys.exit(1)

# ==========================================
# CONSTANTS & CONFIG
# ==========================================
START_YEAR = 2015
END_YEAR = 2026
WINDOW_YEARS = 2
STEP_MONTHS = 1

# Fixed Assets (Always Included)
FIXED_ASSETS = ["SPY", "GLD", "VNQ", "IEF", "TLT"]

# NASDAQ Pool (Hardcoded Major Techs/Growth)
NASDAQ_POOL = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO", "PEP", "COST", 
    "CSCO", "TMUS", "CMCSA", "TXN", "AMD", "NFLX", "QCOM", "INTC", "HON", "AMGN", 
    "SBUX", "GILD", "ADBE", "MDLZ", "PYPL", "ADP", "ISRG", "VRTX", "REGN", "BKNG", 
    "ABNB", "PANW", "SNPS", "CDNS", "KLAC", "ASML", "MELI", "CRWD", "MU", "LRCX",
    "MAR", "CSX", "ORLY", "MNST", "WDAY", "CTAS", "LULU", "ADSK", "PCAR", "LMT",
    "RTX", "UNH", "LLY", "JPM", "V", "MA", "PG", "KO", "DIS", "XOM", "CVX"
]

RESULTS_DIR_CONSTRAINED = "robustness_results"
RESULTS_DIR_UNCONSTRAINED = "robustness_results_no_turnover"

os.makedirs(RESULTS_DIR_CONSTRAINED, exist_ok=True)
os.makedirs(RESULTS_DIR_UNCONSTRAINED, exist_ok=True)

# ==========================================
# 1. DYNAMIC UNIVERSE IDENTIFICATION
# ==========================================

def get_rolling_windows(start_year, end_year, window_years, step_months):
    windows = []
    current_start = datetime(start_year, 1, 16) # Jan 16 to be safe
    final_end = datetime(end_year, 2, 19)
    
    while True:
        current_end = current_start + timedelta(days=365 * window_years)
        if current_end > final_end:
            break
        
        windows.append((current_start, current_end))
        
        # Increment by step_months
        # Simple approx: 30 days * step_months
        current_start += timedelta(days=30 * step_months)
        
    return windows

def get_kospi_top_20_at_date(target_date):
    """
    Uses PyKRX to get Market Cap of KOSPI stocks at a specific date
    and returns the Top 20 tickers.
    """
    # PyKRX date format: YYYYMMDD
    date_str = target_date.strftime("%Y%m%d")
    try:
        df = stock.get_market_cap_by_ticker(date_str, market="KOSPI")
        if df.empty:
            # Maybe weekend/holiday? Try -1 day loop
            for i in range(1, 5):
                prev_date = target_date - timedelta(days=i)
                date_str = prev_date.strftime("%Y%m%d")
                df = stock.get_market_cap_by_ticker(date_str, market="KOSPI")
                if not df.empty:
                    break
        
        if df.empty:
            print(f"Warning: No KOSPI data for {target_date}")
            return []

        # Sort by Market Cap (amount)
        # Columns might vary, usually '시가총액'
        if '시가총액' in df.columns:
            df = df.sort_values(by='시가총액', ascending=False)
            top_20_codes = df.head(20).index.tolist()
            # PyKRX returns codes as strings, e.g. "005930"
            return top_20_codes
        else:
            print("Warning: '시가총액' column not found.")
            return []
            
    except Exception as e:
        print(f"Error fetching KOSPI Top 20 for {target_date}: {e}")
        return []

def identify_universes_and_fetch_dates(windows):
    """
    Loops through all windows.
    For each window START date, identifies:
    1. KOSPI Top 20
    2. NASDAQ Pool (Full List - selection happens later based on data availability)
    
    Returns:
    - universe_map: { (start_date, end_date): { 'kospi': [], 'nasdaq_pool': [], 'fixed': [] } }
    - all_required_tickers: Set of all unique tickers to fetch.
    """
    universe_map = {}
    all_required_tickers = set(FIXED_ASSETS)
    all_required_tickers.update(NASDAQ_POOL) # We need to fetch all to check availability
    
    print(f"Identifying KOSPI Top 20 for {len(windows)} windows...")
    
    kospi_cache = {} # date -> list
    
    for idx, (start, end) in enumerate(windows):
        print(f"Processing Window {idx+1}/{len(windows)}: {start.date()} - {end.date()}")
        
        # 1. KOSPI
        if start.date() in kospi_cache:
            kospi_top_20 = kospi_cache[start.date()]
        else:
            kospi_top_20 = get_kospi_top_20_at_date(start)
            kospi_cache[start.date()] = kospi_top_20
            print(f"  -> Found {len(kospi_top_20)} KOSPI assets.")
            
        # Add to set
        all_required_tickers.update(kospi_top_20)
        
        # Store for this window
        universe_map[(start, end)] = {
            'kospi': kospi_top_20,
            'nasdaq_pool': NASDAQ_POOL,
            'fixed': FIXED_ASSETS
        }
        
    return universe_map, list(all_required_tickers)


# ==========================================
# 2. ROBUST DATA FETCHING
# ==========================================

def fetch_all_data(ticker_list):
    """
    Fetches data for ALL tickers in the list.
    Uses app.fetch_price_data which handles DB buffering.
    Currently, we force a fetch for the entire range (2014 to 2026) to ensure coverage.
    """
    unique_tickers = list(set(ticker_list))
    print(f"Total Unique Assets to Fetch: {len(unique_tickers)}")
    
    # Convert to format expected by app.fetch_price_data: list of dicts or just symbols
    # app.fetch_price_data expects [{'symbol': '...', 'name': '...'}, ...]
    fetch_list = []
    for t in unique_tickers:
        source = 'KRX' if t.isdigit() and len(t) == 6 else 'YF'
        fetch_list.append({'symbol': t, 'name': t, 'source': source})
        
    start_time = datetime.now()
    
    # Fetch from 2014 to ensure enough buffer for 2015 start
    FETCH_START = datetime(2014, 1, 1)
    FETCH_END = datetime(2026, 2, 19)
    
    import time
    CHUNK_SIZE = 5
    joined_df = pd.DataFrame()
    
    # Split fetch_list into chunks
    for i in range(0, len(fetch_list), CHUNK_SIZE):
        chunk = fetch_list[i:i+CHUNK_SIZE]
        print(f"Fetching chunk {i//CHUNK_SIZE + 1}/{(len(fetch_list)-1)//CHUNK_SIZE + 1} ({len(chunk)} assets)...")
        
        # RETRY LOGIC
        max_retries = 3
        backoff_factor = 2
        success = False
        
        for attempt in range(max_retries):
            try:
                # mismatch_action="Exclude Asset"
                chunk_df = app.fetch_price_data(chunk, FETCH_START, FETCH_END, mismatch_action="Exclude Asset")
                
                # Check for empty OR no columns (index only)
                if chunk_df.empty or chunk_df.shape[1] == 0:
                    # Raises Exception to trigger retry logic below
                    raise ValueError("Empty DataFrame returned from fetch_price_data")

                if joined_df.empty:
                    joined_df = chunk_df
                else:
                    joined_df = joined_df.join(chunk_df, how='outer')
                success = True
                break # Success
            except Exception as e:
                print(f"Error fetching chunk {i} (Attempt {attempt+1}/{max_retries}): {e}")
                import time
                wait_time = backoff_factor ** (attempt + 1)
                # Cap wait time
                wait_time = min(wait_time, 60)
                print(f"Waiting {wait_time}s...")
                time.sleep(wait_time)
        
        if not success:
            print(f"Failed to fetch chunk {i} after {max_retries} attempts.")

        # Delay between chunks
        time.sleep(10)
            
    df_fetched = joined_df
    
    print("Data Fetching Complete.")
    print(f"Shape: {df_fetched.shape}")
    return df_fetched

# ==========================================
# 3. BACKTEST EXECUTION
# ==========================================

def run_single_backtest(start_date, end_date, universe_info, full_price_df, turnover_limit=None):
    """
    Runs a backtest for a specific window using the pre-identified universe.
    Dynamically filtering the full_price_df for the specific assets.
    """
    try:
        # 1. Select Assets
        # Union of KOSPI, Fixed
        # For NASDAQ Policy: Check availability in full_price_df at start_date
        
        candidates = []
        candidates.extend(universe_info['kospi'])
        candidates.extend(universe_info['fixed'])
        
        # Check NASDAQ Availability
        nasdaq_candidates = universe_info['nasdaq_pool']
        valid_nasdaq = []
        
        # We need to see if they have valid price at start_date
        # full_price_df indices are Date
        
        # Slice for the window
        # Get data slice from start_date - 252 days (for training) to end_date
        required_start = start_date - timedelta(days=380) # Buffer
        
        # Filter columns that exist in df
        available_cols = [c for c in full_price_df.columns if c in candidates + nasdaq_candidates]
        window_df = full_price_df[available_cols].loc[required_start:end_date].copy()
        
        # Check NASDAQ validity: Must have data at start_date (roughly)
        # We check if first valid index is before start_date
        
        for n in nasdaq_candidates:
            if n in window_df.columns:
                first_valid = window_df[n].first_valid_index()
                if first_valid is not None and first_valid <= start_date:
                    valid_nasdaq.append(n)
        
        # Select Top 20 NASDAQ (Simulated by picking first 20 from our prioritized list)
        top_20_nasdaq = valid_nasdaq[:20]
        
        final_tickers = []
        final_tickers.extend(universe_info['kospi'])
        final_tickers.extend(universe_info['fixed'])
        final_tickers.extend(top_20_nasdaq)
        
        # Filter DF again for final list
        final_cols = [c for c in window_df.columns if c in final_tickers]
        if not final_cols:
            return None
            
        final_df = window_df[final_cols].dropna() 
        
        # Run Backtest
        # We need to mock "tickers" list of dicts for the app functions
        # But app.run_backtest mostly needs the DF and ticker keys
        
        # Ensure we have enough data
        if len(final_df) < 252:
            return None
            
        # Setup Tickers meta
        # Minimal info needed for weight allocation logic if any
        tickers_meta = [{'symbol': c, 'name': c} for c in final_cols] # simplified
        
        # Calculate Log Returns
        log_returns = stats.get_log_returns(final_df)
        
        # Backtest Parameters
        lookback = 252
        rebalance_period = 20 # Monthly
        rf_rate = 0.035
        
        # Call Application Backtest Logic
        # Returns: (backtest_res_df, weights_df, error_msg, stats_pkg)
        res_df, weights_df, err, stats_pkg = app.backtest_portfolio(
            returns_df=log_returns,
            lookback=lookback,
            rebalance_period=rebalance_period,
            rf_rate=rf_rate,
            turnover_limit=turnover_limit
        )
        
        if err:
            print(f"Backtest error for {start_date.date()}: {err}")
            return None
            
        if res_df is None or res_df.empty:
            return None

        # Calculate Metrics (Replicating App Logic)
        # res_df['Portfolio'] is Daily Returns. Need Cumulative for Total Ret/CAGR
        series = (1 + res_df['Portfolio']).cumprod()
        
        # Total Return
        total_ret = (series.iloc[-1] - series.iloc[0]) / series.iloc[0]
        
        # CAGR
        days = (series.index[-1] - series.index[0]).days
        cagr = (series.iloc[-1] / series.iloc[0]) ** (365/days) - 1 if days > 0 else 0
        
        # Volatility & Sharpe (using Log Returns of the cumulative series to match app)
        # Daily Log Returns
        daily_ret = np.log(series / series.shift(1)).dropna()
        if daily_ret.empty:
            vol = 0
            sharpe = 0
        else:
            vol = daily_ret.std() * np.sqrt(252)
            sharpe = (daily_ret.mean() * 252 - rf_rate) / vol if vol > 0 else 0
            
        # Max Drawdown
        roll_max = series.cummax()
        drawdowns = (series - roll_max) / roll_max
        mdd = drawdowns.min()
        
        # Turnover
        avg_turnover = stats_pkg.get('turnover', 0.0) if stats_pkg else 0.0

        row = {
            "Start": start_date.date(),
            "End": end_date.date(),
            "Asset Count": len(final_cols),
            "Total Return": total_ret,
            "CAGR": cagr,
            "Volatility": vol,
            "Max Drawdown": mdd,
            "Sharpe Ratio": sharpe,
            "Avg Turnover (Annualized)": avg_turnover
        }
        return row
        
    except Exception as e:
        print(f"Error in window {start_date.date()}: {e}")
        return None

# ==========================================
# 4. MAIN EXECUTION LOOP
# ==========================================

def main():
    print("Starting Bias-Free Robustness Test...")
    
    # 1. Define Windows
    windows = get_rolling_windows(START_YEAR, END_YEAR, WINDOW_YEARS, STEP_MONTHS)
    print(f"Generated {len(windows)} rolling windows.")
    
    # 2. Identify Universe & Fetch Data
    # This might take time
    universe_map, all_tickers = identify_universes_and_fetch_dates(windows)
    
    # Fetch Data
    print("Fetching Price Data (Chunked)...")
    full_price_df = fetch_all_data(all_tickers)
    
    if full_price_df.empty:
        print("Error: No price data fetched. Exiting.")
        return

    # 3. Use ThreadPool/ProcessPool for Backtests
    # Since we have the data in memory, we can use ProcessPool for CPU bound optimization
    
    # Prepare Inputs
    # We need to run TWO sets: Constrained and Unconstrained
    
    tasks = []
    
    # A. Constrained (Turnover 38%)
    print("Preparing CONSTRAINED tasks...")
    for s, e in windows:
        tasks.append((s, e, universe_map[(s, e)], full_price_df, 0.38, "Constrained"))
        
    # B. Unconstrained
    print("Preparing UNCONSTRAINED tasks...")
    for s, e in windows:
        tasks.append((s, e, universe_map[(s, e)], full_price_df, None, "Unconstrained"))
        
    results_constrained = []
    results_unconstrained = []
    
    print(f"Running {len(tasks)} backtests in parallel...")
    
    # Using ThreadPoolExecutor because 'price_data' is large and pickling it for ProcessPool might be slow/memory intensive?
    # Actually, optimization is CPU heavy. ProcessPool is better if we can handle the data transfer.
    # Let's try ProcessPool but maybe with a smaller max_workers to avoid Memory issues.
    # Or just loop sequentially if it crashes.
    # We'll stick to ThreadPool for safety with shared DataFrame, 
    # OR we can pass just the necessary slice.
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        # submit all
        future_map = {
            executor.submit(run_single_backtest, t[0], t[1], t[2], t[3], t[4]): t[5] 
            for t in tasks
        }
        
        for future in concurrent.futures.as_completed(future_map):
            scen_type = future_map[future]
            try:
                res = future.result()
                if res:
                    if scen_type == "Constrained":
                        results_constrained.append(res)
                    else:
                        results_unconstrained.append(res)
            except Exception as e:
                print(f"Task exception: {e}")

    # 4. Save Results
    print("Saving Results...")
    
    # Constrained
    df_res_c = pd.DataFrame(results_constrained).sort_values(by="Start")
    df_res_c.to_csv(os.path.join(RESULTS_DIR_CONSTRAINED, "robustness_metrics.csv"), index=False)
    if not df_res_c.empty:
        df_res_c.describe().to_csv(os.path.join(RESULTS_DIR_CONSTRAINED, "summary_statistics.csv"))
    
    # Unconstrained
    df_res_u = pd.DataFrame(results_unconstrained).sort_values(by="Start")
    df_res_u.to_csv(os.path.join(RESULTS_DIR_UNCONSTRAINED, "robustness_metrics.csv"), index=False)
    if not df_res_u.empty:
        df_res_u.describe().to_csv(os.path.join(RESULTS_DIR_UNCONSTRAINED, "summary_statistics.csv"))
        
    print("Execution Complete.")

if __name__ == "__main__":
    main()
