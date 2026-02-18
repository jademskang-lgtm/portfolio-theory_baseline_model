
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from unittest.mock import MagicMock
import concurrent.futures

# --- CONFIG ---
RESULTS_DIR = "robustness_results_sp500"
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

# App Config
RF_RATE = 0.035
BENCHMARK_TICKER = "S&P 500 Index (ETF)" # Matching asset_config label for SPY

# --- WORKER FUNCTION ---
def run_period_backtest(start_date, end_date, df_slice_data):
    """
    Runs backtest for a specific period for S&P 500 (Buy and Hold).
    """
    # 1. SETUP MOCK (Reuse simply for app/stats import compatibility if needed, though we might not need app logic for B&H)
    # Actually, we can just compute B&H directly from df_slice_data if SPY is in it.
    
    # We need statistics_engine for log returns if we want consistency, 
    # but B&H is simple: 
    # Daily Log Returns = ln(P_t / P_{t-1})
    
    try:
        # Check if Benchmark Ticker is in data
        if BENCHMARK_TICKER not in df_slice_data.columns:
            return {'error': f"{BENCHMARK_TICKER} not found in data slice"}
            
        prices = df_slice_data[BENCHMARK_TICKER].dropna()
        if prices.empty:
             return {'error': f"{BENCHMARK_TICKER} has no data in this slice"}
             
        # Calculate Log Returns
        # We need the price series aligned to the backtest window (start_date to end_date)
        # The slice passed in includes LOOKBACK buffer, but for B&H 
        # we strictly care about performance FROM start_date TO end_date.
        
        # Filter strictly for the simulation period
        mask = (prices.index >= start_date) & (prices.index <= end_date)
        period_prices = prices.loc[mask]
        
        if period_prices.empty:
             return {'error': "No prices in simulation window"}
        
        # Determine daily log returns
        # ret_t = ln(P_t) - ln(P_{t-1})
        # We need the price just before start_date to get the first return?
        # Or just take period_prices and pct_change?
        # Robustness test usually starts investing AT start_date.
        
        daily_rets = np.log(period_prices / period_prices.shift(1)).dropna()
        
        # 4. CALC METRICS (Identical to previous script)
        total_ret = np.exp(daily_rets.sum()) - 1
        
        days_duration = (daily_rets.index[-1] - daily_rets.index[0]).days
        years_duration = days_duration / 365.25 if days_duration > 0 else 0
        
        cagr = 0.0
        if years_duration > 0:
            cagr = (total_ret + 1)**(1/years_duration) - 1
        
        vol = daily_rets.std() * np.sqrt(252)
        sharpe = (cagr - RF_RATE) / vol if vol > 0 else 0.0
        
        cum_ret = np.exp(daily_rets.cumsum())
        peak = cum_ret.cummax()
        drawdown = (cum_ret - peak) / peak
        max_dd = drawdown.min()
        
        avg_turnover = 0.0 # Buy and Hold

        return {
            'Start Date': start_date.date(),
            'End Date': daily_rets.index[-1].date(),
            'Total Return': total_ret,
            'CAGR': cagr,
            'Volatility': vol,
            'Max Drawdown': max_dd,
            'Sharpe Ratio': sharpe,
            'Avg Turnover (Annualized)': avg_turnover,
            'status': 'success'
        }
        
    except Exception as e:
        return {'error': str(e)}


if __name__ == "__main__":
    # 1. SETUP MAIN MOCK
    sys.path.append(os.getcwd())
    
    st_mock = MagicMock()
    st_mock.cache_data = lambda func: func
    st_mock.secrets = {}
    st_mock.sidebar.checkbox.return_value = False
    
    # Mock inputs for data fetch
    st_mock.number_input.return_value = 252 
    st_mock.date_input.return_value = datetime.now()
    st_mock.radio.return_value = "Exclude Asset"
    st_mock.sidebar.number_input.return_value = 252
    st_mock.sidebar.date_input.return_value = datetime.now()
    st_mock.sidebar.radio.return_value = "Exclude Asset"
    
    st_mock.sidebar.columns.side_effect = lambda n, **kwargs: [MagicMock() for _ in range(n)]
    st_mock.columns.side_effect = lambda n, **kwargs: [MagicMock() for _ in range(n)]
    st_mock.tabs.return_value = [MagicMock() for _ in range(10)]
    st_mock.spinner.return_value.__enter__.return_value = None
    st_mock.empty.return_value = MagicMock()
    st_mock.session_state = {}

    st_mock.selectbox.side_effect = lambda label, options, **kwargs: options[kwargs.get('index', 0)] if options else "Mock"
    st_mock.sidebar.selectbox.side_effect = lambda label, options, **kwargs: options[kwargs.get('index', 0)] if options else "Mock"

    sys.modules['streamlit'] = st_mock
    
    import asset_config
    import portpolio_base_wep as app 
    
    # 2. DEFINITIONS
    print("Configuring Asset Universe...")
    # We only need SPY, but to consistency with DB loading we can just fetch all or just SPY.
    # Let's fetch all to maximize chance of hitting cache.
    kr_df = asset_config.get_kr_stock_list()
    kr_tickers = [{'symbol': row['Code'], 'source': 'KRX', 'name': row['Name']} for _, row in kr_df.iterrows()]
    us_df = asset_config.get_us_stock_list()
    us_tickers = [{'symbol': row['Symbol'], 'source': 'YF', 'name': row['Symbol']} for _, row in us_df.iterrows()]
    indices_tickers = []
    for label, sym, src in asset_config.indices_config:
        indices_tickers.append({'symbol': sym, 'source': src, 'name': label})
    
    ALL_ASSETS = kr_tickers + us_tickers + indices_tickers
    
    # 3. FETCH DATA
    print("Fetching Data (2014-2026)...")
    FETCH_START = datetime(2014, 1, 1)
    FETCH_END = datetime(2026, 2, 19)
    
    df_fetched = app.fetch_price_data(ALL_ASSETS, FETCH_START, FETCH_END, mismatch_action="Exclude Asset")
    
    if df_fetched.empty:
        print("Fatal Error: No data fetched/loaded.")
        sys.exit(1)
        
    df_prices = df_fetched.dropna(axis=1, how='all').dropna()
    print(f"Data Ready. Shape: {df_prices.shape}")
    
    # Ensure SPY is present
    if BENCHMARK_TICKER not in df_prices.columns:
        print(f"Fatal Error: Benchmark ticker {BENCHMARK_TICKER} not found in fetched data.")
        # If SPY failed, maybe we can use indices logic?
        # But SPY is in indices_tickers usually.
        print("Available columns:", df_prices.columns)
        sys.exit(1)

    # 4. PREPARE JOBS
    SIM_DURATION_YEARS = 2
    # Same loop as before
    start_date_cursor = datetime(2024, 2, 16)
    final_start_date = datetime(2015, 1, 16)
    
    tasks = []
    
    print("Scheduling Jobs...")
    while start_date_cursor >= final_start_date:
        bt_start = start_date_cursor
        bt_end = bt_start + timedelta(days=365 * SIM_DURATION_YEARS)
        
        # Buffer not strictly needed for B&H logic written above, but good for consistency
        req_start = bt_start - timedelta(days=60) 
        mask = (df_prices.index >= req_start) & (df_prices.index <= bt_end)
        df_slice = df_prices.loc[mask]
        
        if len(df_slice) >= 20: 
             tasks.append((bt_start, bt_end, df_slice))
        
        curr_month = start_date_cursor.month
        curr_year = start_date_cursor.year
        prev_month = curr_month - 1
        prev_year = curr_year
        if prev_month == 0:
            prev_month = 12
            prev_year -= 1
        try:
            start_date_cursor = datetime(prev_year, prev_month, 16)
        except:
            start_date_cursor = datetime(prev_year, prev_month, 28)
            
    print(f"Total Jobs: {len(tasks)}")
    
    # 5. EXECUTE PARALLEL (Overkill for B&H but keeps structure consistent)
    results_list = []
    max_workers = os.cpu_count() or 4
    print(f"Running on {max_workers} processes...")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_period_backtest, s, e, d): (s) for s, e, d in tasks}
        
        for i, future in enumerate(concurrent.futures.as_completed(futures)):
            s_date = futures[future]
            try:
                res = future.result()
                if 'error' in res:
                    print(f"[{i+1}/{len(tasks)}] Error {s_date.date()}: {res['error']}")
                else:
                    results_list.append(res)
                    if (i+1) % 10 == 0:
                        print(f"Progress: {i+1}/{len(tasks)}")
            except Exception as exc:
                print(f"[{i+1}/{len(tasks)}] Exception {s_date.date()}: {exc}")

    # 6. SAVE
    if results_list:
        df_results = pd.DataFrame(results_list)
        csv_path = os.path.join(RESULTS_DIR, "robustness_metrics.csv")
        df_results.to_csv(csv_path, index=False)
        print(f"Saved results to {csv_path}")
        
        summary = df_results.describe()
        summary_path = os.path.join(RESULTS_DIR, "summary_statistics.csv")
        summary.to_csv(summary_path)

        metrics = ['Total Return', 'CAGR', 'Volatility', 'Max Drawdown', 'Sharpe Ratio']
        plt.figure(figsize=(15, 10))
        for i, metric in enumerate(metrics, 1):
             if metric in df_results.columns:
                plt.subplot(2, 3, i)
                sns.histplot(df_results[metric], kde=True)
                plt.title(metric)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "metrics_distribution.png"))
        
        plt.close()
    else:
        print("No successful results.")
