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
    if 'data_period' not in st.session_state:
        st.session_state['data_period'] = 'Full History'

import portpolio_base_wep as app
import statistics_engine as stats
from pykrx import stock
import asset_config

# --- CONSTANTS ---
START_YEAR = 2015
END_YEAR = 2026
WINDOW_YEARS = 2
STEP_MONTHS = 1

FIXED_ASSETS = ["SPY", "GLD", "VNQ", "IEF", "TLT"]
RESULTS_DIR = "robustness_results_trend_perfect_order"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Static NASDAQ Pool (Current Top 100)
def get_static_nasdaq_pool():
    try:
        df = asset_config.get_nasdaq_100_list()
        if not df.empty:
            return df['Symbol'].tolist()
    except:
        pass
    # Fallback to sector_utils pool if FDR fails or strictly need 100
    return ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "PEP", "COST", 
            "CSCO", "TMUS", "CMCSA", "ADBE", "NFLX", "AMD", "TXN", "INTC", "HON", "AMGN", 
            "INTU", "QCOM", "SBUX", "ISRG", "MDLZ", "GILD", "BKNG", "ADI", "VRTX", "ADP", 
            "REGN", "LRCX", "PYPL", "FISV", "CME", "MU", "CSX", "ATVI", "KLAC", "SNPS", 
            "ASML", "CDNS", "MAR", "MNST", "PANW", "ORLY", "FTNT", "CHTR", "CTAS", "KDP", 
            "AEP", "DXCM", "MCHP", "IDXX", "NXPI", "EXC", "LULU", "ADSK", "AZN", "BIIB"] # Partial list

NASDAQ_POOL = get_static_nasdaq_pool()

# --- 1. UNIVERSE IDENTIFICATION ---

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

def get_kospi_top100_for_date(date_obj):
    """
    Fetches KOSPI Market Cap and returns Top 100 tickers for a specific date.
    Retries previous days if data is missing (weekend/holiday).
    """
    for i in range(5):
        target_date = date_obj - timedelta(days=i)
        d_str = target_date.strftime("%Y%m%d")
        try:
            df = stock.get_market_cap(d_str, market="KOSPI")
            if not df.empty:
                return df.sort_values(by="시가총액", ascending=False).head(100).index.tolist()
        except:
            continue
    return []

def identify_universes(windows):
    """
    Identifies ALL unique tickers needed across all windows.
    For KOSPI, we sample the Top 100 at the start of every month covered by the windows.
    """
    print("Identifying Unique Assets...")
    
    # 1. Generate all unique Month-Start dates from 2014 (buffer) to 2026
    # We span 2015-2026 backtests, requiring data from 2014-2026.
    # To identify KOSPI Top 100 dynamically, we can sample monthly (e.g. 1st of each month).
    # Since rebalancing is every 20 days, monthly sampling is a good enough proxy for the "Candidate Universe".
    # (Or we could try to be exact and map every rebalance date, but that requires knowing the rebalance schedule first).
    
    unique_dates = set()
    s_date = datetime(START_YEAR, 1, 1)
    e_date = datetime(END_YEAR, 3, 1)
    
    curr = s_date
    while curr < e_date:
        unique_dates.add(curr) # 1st of month
        # Next month
        if curr.month == 12:
            curr = datetime(curr.year + 1, 1, 1)
        else:
            curr = datetime(curr.year, curr.month + 1, 1)
            
    date_list = sorted(list(unique_dates))
    print(f"Sampling KOSPI Top 100 for {len(date_list)} months...")
    
    all_tickers = set(FIXED_ASSETS)
    all_tickers.update(NASDAQ_POOL)
    
    # Map: Date(MonthStart) -> User defined KOSPI List 
    # But actually, specific rebalance dates will differ. 
    # Let's simple fetch for these months, and during backtest use the "nearest previous month's list".
    
    kospi_map = {}
    
    def process_date(d):
        t100 = get_kospi_top100_for_date(d)
        return (d, t100)
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        results = list(executor.map(process_date, date_list))
        
    for d, t100 in results:
        kospi_map[d] = t100
        all_tickers.update(t100)
        
    print(f"Total Unique Assets to Fetch: {len(all_tickers)}")
    return list(all_tickers), kospi_map

# --- 2. DATA FETCHING ---

def fetch_data_robust(tickers):
    # Same as before
    print(f"Fetching Price Data (Parallel)...")
    fetch_list = []
    for t in tickers:
        source = 'KRX' if str(t).isdigit() and len(str(t)) == 6 else 'YF'
        fetch_list.append({'symbol': t, 'name': t, 'source': source})
        
    start_dt = datetime(2014, 1, 1) # Need history for MA120 at 2015 start
    end_dt = datetime(2026, 2, 19)
    
    chunk_size = 5
    joined_df = pd.DataFrame()
    chunks = [fetch_list[i:i+chunk_size] for i in range(0, len(fetch_list), chunk_size)]
    
    def process_chunk(chunk):
        for attempt in range(3):
            try:
                # Use a specific logic or verify db first? app.fetch_price_data does it.
                df = app.fetch_price_data(chunk, start_dt, end_dt, mismatch_action="Exclude Asset")
                return df
            except Exception as e:
                time.sleep(1)
        return pd.DataFrame()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        future_to_chunk = {executor.submit(process_chunk, chunk): chunk for chunk in chunks}
        processed = 0
        for future in concurrent.futures.as_completed(future_to_chunk):
            processed += 1
            if processed % 5 == 0:
                print(f"Processed chunk {processed}/{len(chunks)}...")
            
            try:
                df = future.result()
                if not df.empty:
                    # Thread-safe join? Pandas join/concat might not be thread safe if modifying shared obj.
                    # But we are in main thread here (consuming results).
                    if joined_df.empty: joined_df = df
                    else: joined_df = joined_df.join(df, how='outer')
            except Exception as e:
                pass
                
    return joined_df

# --- 3. FILTER & OPTIMIZE ---

def check_perfect_order(series):
    """
    Returns True if MA5 > MA20 > MA60 > MA120 at the last point.
    """
    if len(series) < 120:
        return False
        
    ma5 = series.rolling(5).mean().iloc[-1]
    ma20 = series.rolling(20).mean().iloc[-1]
    ma60 = series.rolling(60).mean().iloc[-1]
    ma120 = series.rolling(120).mean().iloc[-1]
    
    if pd.isna(ma120): return False
    
    return (ma5 > ma20) and (ma20 > ma60) and (ma60 > ma120)

def run_window_backtest(start_date, end_date, price_df, kospi_map):
    # 20-day rebalancing
    rebalance_period = 20
    
    # Identify available trading days in this window
    # We slice price_df slightly larger to get valid days
    req_start = start_date - timedelta(days=10) # Buffer
    window_data = price_df.loc[req_start:end_date]
    if window_data.empty: return None
    
    # We define "trading days" based on a reference asset usually (e.g. SPY or KOSPI), 
    # but here we use the index of the dataframe (union of all).
    all_dates = window_data.index.tolist()
    # Filter only dates >= start_date
    valid_dates = [d for d in all_dates if d >= start_date and d <= end_date]
    
    if not valid_dates: return None
    
    rebalance_dates = valid_dates[::rebalance_period]
    
    # Portfolio Value tracking
    portfolio_value = 1.0
    values = [1.0]
    dates = [valid_dates[0]]
    
    # Current Weights (Asset -> Weight)
    current_weights = {} 
    
    # We iterate intervals: [rebal_date, next_rebal_date]
    for i in range(len(rebalance_dates)):
        curr_date = rebalance_dates[i]
        next_date = rebalance_dates[i+1] if i + 1 < len(rebalance_dates) else valid_dates[-1]
        
        # 1. Identify Candidate Universe
        # KOSPI: Use list from nearest Month Start
        month_key = datetime(curr_date.year, curr_date.month, 1)
        kospi_candidates = kospi_map.get(month_key, [])
        # If explicit key missing, try finding nearest?
        # For simplicity, if exact month missing, iterate keys.
        if not kospi_candidates:
             # fallback
             kospi_candidates = []
             
        candidates = set(kospi_candidates)
        candidates.update(NASDAQ_POOL)
        candidates.update(FIXED_ASSETS)
        
        # 2. Filter: Perfect Order
        # We need history [curr_date - 180days : curr_date]
        hist_start = curr_date - timedelta(days=200)
        hist_slice = price_df.loc[hist_start:curr_date]
        
        valid_assets = []
        for ticker in candidates:
            if ticker in hist_slice.columns:
                series = hist_slice[ticker].dropna()
                if check_perfect_order(series):
                    valid_assets.append(ticker)
        
        # 3. Optimize (Max Sharpe, Unconstrained)
        target_weights = {}
        if not valid_assets:
            # All Cash (Return 0)
            pass
        else:
            # Prepare returns for optimizer (last 252 days or strict window?)
            # App uses 252 lookback.
            opt_start = curr_date - timedelta(days=400) # Buffer
            opt_slice = price_df[valid_assets].loc[opt_start:curr_date].iloc[-252:]
            
            if len(opt_slice) > 60: # Min data constraint
                try:
                    log_ret = stats.get_log_returns(opt_slice)
                    # Optimize
                    w = app.optimize_portfolio(
                        log_ret, 
                        strategy="Max Sharpe", 
                        risk_model="Sample Covariance", 
                        rf_rate=0.035
                    )
                    # w is numpy array of weights corresponding to log_ret.columns (valid_assets)
                    if w is not None and len(w) == len(valid_assets):
                        target_weights = dict(zip(valid_assets, w))
                except:
                    pass
        
        # 4. Simulate Period [curr_date : next_date]
        # Get prices for this interval
        period_prices = price_df.loc[curr_date:next_date]
        if period_prices.empty or len(period_prices) < 2:
            continue
            
        # Calculate daily returns of the portfolio
        # P_t = P_{t-1} * (1 + sum(w_i * r_i))
        period_ret = period_prices.pct_change().fillna(0)
        
        # If we have weights
        if target_weights:
            # Filter weights for assets that actually exist in this slice
            safe_weights = {k:v for k,v in target_weights.items() if k in period_ret.columns}
            # Re-normalize if dropped
            total_w = sum(safe_weights.values())
            if total_w > 0:
                safe_weights = {k:v/total_w for k,v in safe_weights.items()}
                
                # Daily Portfolio Return
                # ret_p = sum(w * r)
                # use dot product
                w_vec = pd.Series(safe_weights)
                # Align columns
                common = period_ret.columns.intersection(w_vec.index)
                daily_weighted_ret = period_ret[common].dot(w_vec[common])
                
                # Update Portfolio Value
                cumulative_ret = (1 + daily_weighted_ret).cumprod()
                
                # Scale portfolio value
                # slice starts at 0.0 return (1.0 factor). 
                # value trajectory: current_val * cumulative_factor
                # Careful: period_prices includes curr_date (start). 
                # pct_change at curr_date is NaN (filled 0).
                # element 0 is 1.0. 
                
                step_values = portfolio_value * cumulative_ret
                # Append to records (skip first one as it is curr_date which is already recorded? No)
                # dates include curr_date.
                
                # Extend lists
                # Avoid dupes: simulation interval is [T, T+20]. Next loop starts at T+20.
                # So we record T+1 ... T+20.
                
                new_dates = period_ret.index[1:]
                new_vals = step_values.iloc[1:].tolist()
                
                values.extend(new_vals)
                dates.extend(new_dates)
                
                portfolio_value = step_values.iloc[-1]
            else:
                # Weights dropped -> Cash
                # Flat value
                new_dates = period_ret.index[1:]
                new_vals = [portfolio_value] * len(new_dates)
                values.extend(new_vals)
                dates.extend(new_dates)
        else:
            # Cash
            new_dates = period_ret.index[1:]
            new_vals = [portfolio_value] * len(new_dates)
            values.extend(new_vals)
            dates.extend(new_dates)
            
    # Calculate Metrics for this Window
    final_val = values[-1]
    total_ret = final_val - 1.0
    
    # Create Series
    s_series = pd.Series(values, index=dates)
    s_series = s_series[~s_series.index.duplicated(keep='last')]
    
    # CAGR
    days = (dates[-1] - dates[0]).days
    cagr = (final_val) ** (365/days) - 1 if days > 0 else 0
    
    # Sharpe
    daily_ret = s_series.pct_change().dropna()
    vol = daily_ret.std() * np.sqrt(252)
    sharpe = (daily_ret.mean() * 252 - 0.035) / vol if vol > 0 else 0
    
    # MDD
    mdd = ((s_series - s_series.cummax()) / s_series.cummax()).min()
    
    return {
        "Start": start_date.date(),
        "End": end_date.date(),
        "Total Return": total_ret,
        "CAGR": cagr,
        "Volatility": vol,
        "Max Drawdown": mdd,
        "Sharpe Ratio": sharpe
    }

def main():
    print("Starting Trend Following Robustness Test...")
    windows = get_rolling_windows(START_YEAR, END_YEAR, WINDOW_YEARS, STEP_MONTHS)
    
    # 1. Universe
    all_tickers, kospi_map = identify_universes(windows)
    
    # 2. Fetch
    price_df = fetch_data_robust(all_tickers)
    if price_df.empty: return
    
    # 3. Backtest Windows
    print("Running Backtests...")
    results = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(run_window_backtest, s, e, price_df, kospi_map): (s,e) for s,e in windows}
        
        for f in concurrent.futures.as_completed(futures):
            res = f.result()
            if res:
                results.append(res)
                print(f"Finished window {res['Start']}")
                
    # 4. Save
    df = pd.DataFrame(results).sort_values("Start")
    df.to_csv(os.path.join(RESULTS_DIR, "summary_statistics.csv"), index=False)
    print(f"Saved to {RESULTS_DIR}")

if __name__ == "__main__":
    main()
