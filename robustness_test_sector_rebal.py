import os
import sys
import pandas as pd
import numpy as np
import concurrent.futures
import time
from datetime import datetime, timedelta

# Ensure import from parent
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Mock Streamlit
from unittest.mock import MagicMock
import streamlit as st
if not st.runtime.exists():
    st.set_page_config = MagicMock()
    st.title = MagicMock()
    st.write = MagicMock()
    st.columns = lambda x: [MagicMock() for _ in range(x)]
    st.sidebar = MagicMock()
    st.sidebar.columns = lambda x: [MagicMock() for _ in range(x)]
    st.success = MagicMock()
    st.warning = MagicMock()
    st.error = MagicMock()
    # Session State
    if 'data_period' not in st.session_state:
        st.session_state['data_period'] = 'Full History'

import portpolio_base_wep as app
import statistics_engine as stats
from pykrx import stock
import sector_utils

# CONSTANTS
START_YEAR = 2015
END_YEAR = 2026
WINDOW_YEARS = 2
STEP_MONTHS = 1

FIXED_ASSETS = ["SPY", "GLD", "VNQ", "IEF", "TLT"]
RESULTS_DIR_CONSTRAINED = "robustness_results_sector_rebal_constrained"
RESULTS_DIR_UNCONSTRAINED = "robustness_results_sector_rebal_unconstrained"

os.makedirs(RESULTS_DIR_CONSTRAINED, exist_ok=True)
os.makedirs(RESULTS_DIR_UNCONSTRAINED, exist_ok=True)


# KOSPI INDUSTRY INDICES (Approximate standard sectors)
# 1005: Food, 1006: Textile, 1008: Chem, 1009: Pharm, 1010: Non-Metal, 
# 1011: Steel, 1012: Mach, 1013: Elec/Elec, 1014: MedPrec, 1015: TransEquip, 
# 1016: Dist, 1017: Power, 1018: Const, 1019: Trans, 1020: Comm, 
# 1021: Fin, 1022: Bank, 1024: Sec, 1025: Ins, 1026: SVC
KOSPI_SECTOR_INDICES = [
    "1005", "1006", "1008", "1009", "1010", "1011", "1012", "1013", 
    "1014", "1015", "1016", "1017", "1018", "1019", "1020", "1021", 
    "1022", "1024", "1025", "1026"
]

def get_rolling_windows(start_year, end_year, window_years, step_months):
    windows = []
    current_start = datetime(start_year, 1, 16)
    final_end = datetime(end_year, 2, 19)
    while True:
        current_end = current_start + timedelta(days=365 * window_years)
        if current_end > final_end:
            break
        windows.append((current_start, current_end))
        current_start += timedelta(days=30 * step_months)
    return windows

def get_kospi_sector_top2(target_date):
    """
    For each sectory index, get constituents, get their market cap, pick Top 2.
    """
    date_str = target_date.strftime("%Y%m%d")
    selected_tickers = set()
    
    # Pre-fetch Market Cap for entire KOSPI to avoid N calls?
    # stock.get_market_cap(date, market="KOSPI") returns all.
    try:
        cap_df = stock.get_market_cap(date_str, market="KOSPI")
        if cap_df.empty:
             # Retry logic for weekends
             for i in range(1, 5):
                prev = target_date - timedelta(days=i)
                d_str = prev.strftime("%Y%m%d")
                cap_df = stock.get_market_cap(d_str, market="KOSPI")
                if not cap_df.empty:
                    date_str = d_str 
                    break
                    
        if cap_df.empty:
            return []
            
        # Optimization: Fetch sector constituents in parallel? 
        # Actually calling get_index_portfolio_deposit_file 20 times per date is the bottleneck.
        # But maybe we can just do it sequentially if it's fast? 
        # The main bottleneck is probably the 111 dates * 20 sectors.
        
        # Let's try to fetch this date's sectors in parallel
        # Or even better: identify_universes runs windows in parallel
    except Exception as e:
        return []
        
    local_sectors = []
    
    def process_sector(idx):
        try:
            constituents = stock.get_index_portfolio_deposit_file(idx, date_str) # Pass date!
            valid_cons = [c for c in constituents if c in cap_df.index]
            if not valid_cons: return []
            sector_df = cap_df.loc[valid_cons].sort_values(by="시가총액", ascending=False)
            return sector_df.head(2).index.tolist()
        except:
            return []

    # Using ThreadPool inside this function might be nested if we parallelize windows.
    # Let's parallelize indices here.
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(process_sector, KOSPI_SECTOR_INDICES))
        
    for r in results:
        selected_tickers.update(r)

    return list(selected_tickers)

def get_nasdaq_sector_top2(universe_pool):
    """
    Select Top 2 per GICS sector from the pool.
    """
    # Group by Sector
    sectors = {}
    for t in universe_pool:
        sec = sector_utils.get_nasdaq_sector(t)
        if sec not in sectors:
            sectors[sec] = []
        sectors[sec].append(t)
        
    selected = []
    for sec, tickers in sectors.items():
        selected.extend(tickers[:2])
        
    return selected

def identify_universes(windows):
    universe_map = {}
    all_tickers = set(FIXED_ASSETS)
    nasdaq_selected = get_nasdaq_sector_top2(sector_utils.ORIGINAL_POOL)
    
    print(f"Identifying Universes for {len(windows)} windows (Parallel)...")
    
    # Helper to process one window
    def process_window(window_tuple):
        idx, start, end = window_tuple
        # Progress print
        if idx % 5 == 0:
            print(f"Processing Window {idx+1}/{len(windows)}: {start.date()}")
            
        try:
            kospi_sel = get_kospi_sector_top2(start)
            return (start, end, kospi_sel)
        except Exception as e:
            print(f"Error in window {start.date()}: {e}")
            return (start, end, [])

    # Parallelize Windows
    # 20 workers to speed up network I/O
    window_args = [(i, w[0], w[1]) for i, w in enumerate(windows)]
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        results = list(executor.map(process_window, window_args))
        
    for start, end, kospi_sel in results:
        all_tickers.update(kospi_sel)
        all_tickers.update(nasdaq_selected)
        universe_map[(start, end)] = {
            'kospi': kospi_sel,
            'nasdaq': nasdaq_selected,
            'fixed': FIXED_ASSETS
        }
    
    print(f"Universe Identification Complete. Total Unique Assets: {len(all_tickers)}")
    return universe_map, list(all_tickers)

def fetch_data_robust(tickers):
    print("Pre-fetching Price Data...")
    
    fetch_list = []
    for t in tickers:
        source = 'KRX' if t.isdigit() and len(t) == 6 else 'YF'
        fetch_list.append({'symbol': t, 'name': t, 'source': source})
        
    start_dt = datetime(2014, 1, 1)
    end_dt = datetime(2026, 2, 19)
    
    # Chunking
    chunk_size = 5
    joined_df = pd.DataFrame()
    
    for i in range(0, len(fetch_list), chunk_size):
        chunk = fetch_list[i:i+chunk_size]
        print(f"Fetching chunk {i//chunk_size + 1}...")
        
        for attempt in range(3):
            try:
                df = app.fetch_price_data(chunk, start_dt, end_dt, mismatch_action="Exclude Asset")
                if df.empty and len(chunk) > 0:
                     raise ValueError("Empty DF")
                
                if joined_df.empty:
                    joined_df = df
                else:
                    joined_df = joined_df.join(df, how='outer')
                break
            except Exception as e:
                print(f"Retry {attempt+1}: {e}")
                time.sleep(2 ** (attempt + 1))
        
        time.sleep(1) # polite delay
        
    return joined_df

def run_backtest(start, end, univ, price_df, turnover_limit):
    try:
        # Filter Assets
        assets = univ['kospi'] + univ['nasdaq'] + univ['fixed']
        # Check availability
        available = [c for c in price_df.columns if c in assets]
        
        # Slice Time
        req_start = start - timedelta(days=380)
        window_df = price_df[available].loc[req_start:end].copy().dropna(axis=1, how='all')
        
        # Remove assets with too much missing data
        # Must have data at start
        valid_cols = []
        for c in window_df.columns:
            first = window_df[c].first_valid_index()
            if first and first <= start:
                valid_cols.append(c)
                
        final_df = window_df[valid_cols].dropna()
        if len(final_df) < 252:
            return None
            
        # Log Returns
        log_ret = stats.get_log_returns(final_df)
        
        res_df, weights, err, stats_pkg = app.backtest_portfolio(
            returns_df=log_ret,
            lookback=252,
            rebalance_period=20, # EXPLICITLY REBALANCE EVERY 20 TRADING DAYS
            rf_rate=0.035,
            turnover_limit=turnover_limit
        )
        
        if err or res_df is None or res_df.empty:
            return None
            
        # Metrics
        series = (1 + res_df['Portfolio']).cumprod()
        total_ret = (series.iloc[-1] / series.iloc[0]) - 1
        days = (series.index[-1] - series.index[0]).days
        cagr = (series.iloc[-1] / series.iloc[0]) ** (365/days) - 1 if days > 0 else 0
        
        daily_log = np.log(series / series.shift(1)).dropna()
        vol = daily_log.std() * np.sqrt(252)
        sharpe = (daily_log.mean() * 252 - 0.035) / vol if vol > 0 else 0
        
        mdd = ((series - series.cummax()) / series.cummax()).min()
        turnover = stats_pkg.get('turnover', 0.0)
        
        return {
            "Start": start.date(),
            "End": end.date(),
            "Asset Count": len(valid_cols),
            "Total Return": total_ret,
            "CAGR": cagr,
            "Volatility": vol,
            "Max Drawdown": mdd,
            "Sharpe Ratio": sharpe,
            "Avg Turnover (Annualized)": turnover
        }
    except Exception as e:
        print(f"Error {start.date()}: {e}")
        return None

def main():
    print("Starting Sector-Based Robustness Test...")
    windows = get_rolling_windows(START_YEAR, END_YEAR, WINDOW_YEARS, STEP_MONTHS)
    
    # 1. Universe
    univ_map, all_tickers = identify_universes(windows)
    
    # 2. Fetch
    price_df = fetch_data_robust(all_tickers)
    if price_df.empty:
        return
        
    # 3. Backtest
    tasks = []
    # Constrained
    for s, e in windows:
        tasks.append((s, e, univ_map[(s, e)], price_df, 0.38, "Constrained"))
    # Unconstrained
    for s, e in windows:
        tasks.append((s, e, univ_map[(s, e)], price_df, None, "Unconstrained"))
        
    results_c = []
    results_u = []
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(run_backtest, t[0], t[1], t[2], t[3], t[4]): t[5] for t in tasks}
        for f in concurrent.futures.as_completed(futures):
            stype = futures[f]
            res = f.result()
            if res:
                if stype == "Constrained": results_c.append(res)
                else: results_u.append(res)
                
    # 4. Save
    pd.DataFrame(results_c).sort_values("Start").to_csv(os.path.join(RESULTS_DIR_CONSTRAINED, "summary_statistics.csv"), index=False)
    pd.DataFrame(results_u).sort_values("Start").to_csv(os.path.join(RESULTS_DIR_UNCONSTRAINED, "summary_statistics.csv"), index=False)
    
    print("Complete.")

if __name__ == "__main__":
    main()
