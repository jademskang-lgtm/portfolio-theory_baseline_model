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
RESULTS_DIR = "robustness_results_trend_v2"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Static NASDAQ Pool (Current Top 100)
def get_static_nasdaq_pool():
    try:
        df = asset_config.get_nasdaq_100_list()
        if not df.empty:
            return df['Symbol'].tolist()
    except:
        pass
    # Fallback
    return ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "PEP", "COST", 
            "CSCO", "TMUS", "CMCSA", "ADBE", "NFLX", "AMD", "TXN", "INTC", "HON", "AMGN", 
            "INTU", "QCOM", "SBUX", "ISRG", "MDLZ", "GILD", "BKNG", "ADI", "VRTX", "ADP", 
            "REGN", "LRCX", "PYPL", "FISV", "CME", "MU", "CSX", "ATVI", "KLAC", "SNPS", 
            "ASML", "CDNS", "MAR", "MNST", "PANW", "ORLY", "FTNT", "CHTR", "CTAS", "KDP", 
            "AEP", "DXCM", "MCHP", "IDXX", "NXPI", "EXC", "LULU", "ADSK", "AZN", "BIIB"]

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
    print("Identifying Unique Assets...")
    unique_dates = set()
    s_date = datetime(START_YEAR, 1, 1)
    e_date = datetime(END_YEAR, 3, 1)
    
    curr = s_date
    while curr < e_date:
        unique_dates.add(curr)
        if curr.month == 12:
            curr = datetime(curr.year + 1, 1, 1)
        else:
            curr = datetime(curr.year, curr.month + 1, 1)
            
    date_list = sorted(list(unique_dates))
    print(f"Sampling KOSPI Top 100 for {len(date_list)} months...")
    
    all_tickers = set(FIXED_ASSETS)
    all_tickers.update(NASDAQ_POOL)
    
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
    print(f"Fetching Price Data (Parallel)...")
    fetch_list = []
    for t in tickers:
        source = 'KRX' if str(t).isdigit() and len(str(t)) == 6 else 'YF'
        fetch_list.append({'symbol': t, 'name': t, 'source': source})
        
    start_dt = datetime(2014, 1, 1) 
    end_dt = datetime(2026, 2, 19)
    
    chunk_size = 5
    joined_df = pd.DataFrame()
    chunks = [fetch_list[i:i+chunk_size] for i in range(0, len(fetch_list), chunk_size)]
    
    def process_chunk(chunk):
        for attempt in range(3):
            try:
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
                    if joined_df.empty: joined_df = df
                    else: joined_df = joined_df.join(df, how='outer')
            except Exception as e:
                pass
                
    return joined_df

# --- 3. FILTER & OPTIMIZE (V2) ---

def check_trend_v2(series):
    """
    Conditions:
    1. MA20 > MA60 (Golden Cross state)
    2. 10-day Momentum > 0 for 3 consecutive days (t, t-1, t-2)
    """
    if len(series) < 60: # Need at least 60 for MA, but Mom check needs recent data
        return False
        
    # Calculate MAs
    ma20 = series.rolling(20).mean().iloc[-1]
    ma60 = series.rolling(60).mean().iloc[-1]
    
    if pd.isna(ma20) or pd.isna(ma60): return False
    
    # Condition 1: MA20 > MA60
    cond_ma = ma20 > ma60
    if not cond_ma: return False
    
    # Condition 2: 10-day Momentum Positive for 3 days
    # Mom = Price / Price_lag10 - 1
    # We need last 3 days: t, t-1, t-2
    # So we need rolling momentum or just calc for last 3 points
    # series index: ... t-2, t-1, t (last)
    
    if len(series) < 13: # 10 lag + 3 days
        return False
        
    # Get last 3 momentum values
    # Ref: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pct_change.html is 1-period
    # We want 10-period return
    
    # Let's slice last 15 days to be safe
    recent = series.iloc[-15:]
    # Calculate 10-day ROC
    mom = recent.pct_change(10) # this gives (p_t / p_{t-10} - 1)
    
    # Check last 3 values are positive
    if len(mom) < 3: return False
    
    last3_mom = mom.iloc[-3:]
    cond_mom = (last3_mom > 0).all()
    
    return cond_ma and cond_mom

def run_window_backtest(start_date, end_date, price_df, kospi_map):
    rebalance_period = 20
    req_start = start_date - timedelta(days=10)
    window_data = price_df.loc[req_start:end_date]
    if window_data.empty: return None
    
    all_dates = window_data.index.tolist()
    valid_dates = [d for d in all_dates if d >= start_date and d <= end_date]
    
    if not valid_dates: return None
    
    rebalance_dates = valid_dates[::rebalance_period]
    
    portfolio_value = 1.0
    values = [1.0]
    dates = [valid_dates[0]]
    
    current_weights = {} 
    
    for i in range(len(rebalance_dates)):
        curr_date = rebalance_dates[i]
        next_date = rebalance_dates[i+1] if i + 1 < len(rebalance_dates) else valid_dates[-1]
        
        # 1. Candidate Universe
        month_key = datetime(curr_date.year, curr_date.month, 1)
        kospi_candidates = kospi_map.get(month_key, [])
        if not kospi_candidates: kospi_candidates = []
             
        candidates = set(kospi_candidates)
        candidates.update(NASDAQ_POOL)
        candidates.update(FIXED_ASSETS)
        
        # 2. Filter: Trend V2
        # Need history [curr_date - 100days : curr_date] (buffer for 60ma)
        hist_start = curr_date - timedelta(days=150)
        hist_slice = price_df.loc[hist_start:curr_date]
        
        valid_assets = []
        for ticker in candidates:
            if ticker in hist_slice.columns:
                series = hist_slice[ticker].dropna()
                if check_trend_v2(series):
                    valid_assets.append(ticker)
        
        # 3. Optimize (Max Sharpe)
        target_weights = {}
        if not valid_assets:
            pass
        else:
            opt_start = curr_date - timedelta(days=400)
            opt_slice = price_df[valid_assets].loc[opt_start:curr_date].iloc[-252:]
            
            if len(opt_slice) > 60:
                try:
                    log_ret = stats.get_log_returns(opt_slice)
                    w = app.optimize_portfolio(
                        log_ret, 
                        strategy="Max Sharpe", 
                        risk_model="Sample Covariance", 
                        rf_rate=0.035
                    )
                    if w is not None and len(w) == len(valid_assets):
                        target_weights = dict(zip(valid_assets, w))
                except:
                    pass
        
        # 4. Simulate
        period_prices = price_df.loc[curr_date:next_date]
        if period_prices.empty or len(period_prices) < 2:
            continue
            
        period_ret = period_prices.pct_change().fillna(0)
        
        if target_weights:
            safe_weights = {k:v for k,v in target_weights.items() if k in period_ret.columns}
            total_w = sum(safe_weights.values())
            if total_w > 0:
                safe_weights = {k:v/total_w for k,v in safe_weights.items()}
                w_vec = pd.Series(safe_weights)
                common = period_ret.columns.intersection(w_vec.index)
                daily_weighted_ret = period_ret[common].dot(w_vec[common])
                cumulative_ret = (1 + daily_weighted_ret).cumprod()
                step_values = portfolio_value * cumulative_ret
                
                new_dates = period_ret.index[1:]
                new_vals = step_values.iloc[1:].tolist()
                
                values.extend(new_vals)
                dates.extend(new_dates)
                portfolio_value = step_values.iloc[-1]
            else:
                new_dates = period_ret.index[1:]
                new_vals = [portfolio_value] * len(new_dates)
                values.extend(new_vals)
                dates.extend(new_dates)
        else:
            new_dates = period_ret.index[1:]
            new_vals = [portfolio_value] * len(new_dates)
            values.extend(new_vals)
            dates.extend(new_dates)
            
    final_val = values[-1]
    total_ret = final_val - 1.0
    
    s_series = pd.Series(values, index=dates)
    s_series = s_series[~s_series.index.duplicated(keep='last')]
    
    days = (dates[-1] - dates[0]).days
    cagr = (final_val) ** (365/days) - 1 if days > 0 else 0
    
    daily_ret = s_series.pct_change().dropna()
    vol = daily_ret.std() * np.sqrt(252)
    sharpe = (daily_ret.mean() * 252 - 0.035) / vol if vol > 0 else 0
    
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
    print("Starting Trend V2 Robustness Test (MA20>60 + 3-Day Mom>0)...")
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
            try:
                res = f.result()
                if res:
                    results.append(res)
                    print(f"Finished window {res['Start']}")
            except Exception as e:
                print(f"Window failed: {e}")
                
    # 4. Save
    df = pd.DataFrame(results).sort_values("Start")
    df.to_csv(os.path.join(RESULTS_DIR, "summary_statistics.csv"), index=False)
    print(f"Saved to {RESULTS_DIR}")

if __name__ == "__main__":
    main()
