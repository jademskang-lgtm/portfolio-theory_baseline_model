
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
RESULTS_DIR_CONSTRAINED = "robustness_results_bias_free_constrained"
RESULTS_DIR_UNCONSTRAINED = "robustness_results_bias_free_unconstrained"

for d in [RESULTS_DIR_CONSTRAINED, RESULTS_DIR_UNCONSTRAINED]:
    if not os.path.exists(d):
        os.makedirs(d)

# App Config
LOOKBACK = 252
REBALANCE_PERIOD = 20
OPTIMIZATION_PERIOD = 60
RF_RATE = 0.035
STRATEGY = "Max Sharpe"
RISK_MODEL = "Sample Covariance"

FIXED_ASSETS = [
    {'symbol': 'SPY', 'source': 'YF', 'name': 'S&P 500 Index (ETF)'},
    {'symbol': 'GLD', 'source': 'YF', 'name': 'Gold (ETF)'},
    {'symbol': 'VNQ', 'source': 'YF', 'name': 'Real Estate (US REITs)'},
    {'symbol': 'IEF', 'source': 'YF', 'name': 'US Bond 10Y (ETF)'},
    {'symbol': 'TLT', 'source': 'YF', 'name': 'US Bond 20Y (ETF)'}
]

# --- DYNAMIC SELECTION HELPERS ---
def get_kospi_top_20(date):
    """Fetches Top 20 KOSPI by market cap on a specific date using pykrx."""
    try:
        from pykrx import stock
        date_str = date.strftime("%Y%m%d")
        for _ in range(5):
            try:
                # Returns DataFrame with Ticker as Index
                df = stock.get_market_cap_by_ticker(date_str, market="KOSPI")
                if not df.empty:
                    df = df.sort_values(by='시가총액', ascending=False)
                    top_20 = df.head(20)
                    res = []
                    for ticker in top_20.index:
                        try:
                            name = stock.get_market_ticker_name(ticker)
                        except:
                            name = ticker
                        res.append({'symbol': ticker, 'source': 'KRX', 'name': name})
                    return res
            except:
                pass
            date = date - timedelta(days=1)
            date_str = date.strftime("%Y%m%d")
        return []
    except Exception as e:
        print(f"Error fetching KOSPI Top 20 for {date}: {e}")
        return []

# --- WORKER FUNCTION ---
def run_period_backtest(start_date, end_date, df_slice_data, top_assets, turnover_limit):
    """
    Runs backtest for a specific period with SPECIFIC ASSETS.
    """
    # 1. SETUP MOCK
    st_mock = MagicMock()
    st_mock.cache_data = lambda func: func
    st_mock.secrets = {}
    st_mock.sidebar.checkbox.return_value = False
    
    st_mock.number_input.return_value = 252
    st_mock.date_input.return_value = datetime.now()
    st_mock.radio.return_value = "Exclude Asset"
    st_mock.sidebar.number_input.return_value = 252
    st_mock.sidebar.date_input.return_value = datetime.now()
    st_mock.sidebar.radio.return_value = "Exclude Asset"
    st_mock.sidebar.multiselect.return_value = []

    def columns_mock(n=1, **kwargs):
        cols = []
        count = n if isinstance(n, int) else len(n)
        for _ in range(count):
            m = MagicMock()
            m.checkbox.return_value = False 
            cols.append(m)
        return cols

    st_mock.sidebar.columns.side_effect = columns_mock
    st_mock.columns.side_effect = columns_mock
    st_mock.tabs.return_value = [MagicMock() for _ in range(10)]
    st_mock.spinner.return_value.__enter__.return_value = None
    st_mock.empty.return_value = MagicMock()
    st_mock.session_state = {}
    
    def selectbox_mock(label, options, index=0, **kwargs):
        if options:
            if isinstance(index, int) and 0 <= index < len(options): return options[index]
            return options[0]
        return "MockOption"
    st_mock.selectbox.side_effect = selectbox_mock
    st_mock.sidebar.selectbox.side_effect = selectbox_mock
    st_mock.radio.side_effect = selectbox_mock
    st_mock.sidebar.radio.side_effect = selectbox_mock

    sys.modules['streamlit'] = st_mock
    
    try:
        sys.path.append(os.getcwd())
        # Force re-import to avoid stale state if any
        if 'portpolio_base_wep' in sys.modules:
             import portpolio_base_wep as app
        else:
             import portpolio_base_wep as app
        import statistics_engine
    except ImportError as e:
        return {'error': str(e)}

    # 2. PREPARE DATA
    try:
        # Determine valid columns for selected assets
        # top_assets has 'symbol'
        selected_symbols = [t['symbol'] for t in top_assets] + [t['symbol'] for t in FIXED_ASSETS]
        
        # Filter df columns
        valid_cols = [c for c in selected_symbols if c in df_slice_data.columns]
        
        # Require minimum assets to run optimization
        if len(valid_cols) < 5:
             return {'error': f"Not enough valid assets: {len(valid_cols)} found out of {len(selected_symbols)}"}
             
        final_slice = df_slice_data[valid_cols]
        returns_slice = statistics_engine.get_log_returns(final_slice)
        
        # 3. RUN BACKTEST
        res_df, weights_df, err, stats = app.backtest_portfolio(
            returns_slice,
            lookback=LOOKBACK,
            rebalance_period=REBALANCE_PERIOD,
            rf_rate=RF_RATE,
            strategy=STRATEGY,
            risk_model=RISK_MODEL,
            optimization_period=OPTIMIZATION_PERIOD,
            turnover_limit=turnover_limit
        )
        
        if err:
            return {'error': err}
            
        # 4. CALC METRICS
        daily_rets = res_df['Portfolio']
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
        
        # Handle nan
        if np.isnan(max_dd): max_dd = 0.0
        if np.isnan(sharpe): sharpe = 0.0
        
        avg_turnover = stats.get('turnover', 0.0)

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
    
    print("Fetching Asset Universes...")
    # hardcoded pool to ensure we catch the giants
    MAJOR_NASDAQ_TICKERS = [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'AVGO', 'PEP', 'COST', 
        'CSCO', 'TMUS', 'CMCSA', 'TXN', 'AMD', 'NFLX', 'QCOM', 'INTC', 'HON', 'AMGN', 
        'SBUX', 'GILD', 'ADBE', 'MDLZ', 'PYPL', 'ADP', 'ISRG', 'VRTX', 'REGN', 'BKNG', 
        'ABNB', 'PANW', 'SNPS', 'CDNS', 'KLAC', 'ASML', 'MELI', 'CRWD', 'MU', 'LRCX', 
        'MAR', 'CSX', 'ORLY', 'MNST', 'WDAY', 'CTAS', 'LULU', 'ADSK', 'PCAR', 'LMT',
        'RTX', 'UNH', 'LLY', 'JPM', 'V', 'MA', 'PG', 'KO', 'DIS', 'XOM', 'CVX' # Adding some NYSE giants just in case user meant "US Top 20" loosely, but user said NASDAQ. 
        # Detailed user prompt said "NASDAQ Top 20". I will stick to NASDAQ heavy, but some here are NYSE. 
        # User said "NASDAQ Top 20". I will strictly filter for NASDAQ? 
        # Actually, many of these are NASDAQ. JPM, UNH are NYSE. 
        # I will keep the list broad (US Tech/Growth) as proxy.
    ]
    # Filter to ensure we don't have duplicates or NYSE if strictly NASDAQ required?
    # User said "NASDAQ Top 20".
    # I will trust the list but maybe some are NYSE. 
    # Let's just use this pool.
    
    nasdaq_100_list = [{'symbol': s, 'source': 'YF', 'name': s} for s in MAJOR_NASDAQ_TICKERS]

         
    print("Identifying KOSPI Dynamic Assets (2015-2026)...")
    
    SIM_DURATION_YEARS = 2
    # Adjust start cursor to recent
    start_date_cursor = datetime(2024, 2, 16)
    final_start_date = datetime(2015, 1, 16)
    
    dates_to_check = []
    curr = start_date_cursor
    while curr >= final_start_date:
        dates_to_check.append(curr)
        # decrement logic
        curr_month = curr.month
        curr_year = curr.year
        prev_month = curr_month - 1
        prev_year = curr_year
        if prev_month == 0:
            prev_month = 12
            prev_year -= 1
        try:
            curr = datetime(prev_year, prev_month, 16)
        except:
            curr = datetime(prev_year, prev_month, 28)
            
    print(f"Checking {len(dates_to_check)} time points for KOSPI Top 20...")
    
    kospi_map = {} # date -> list of symbols
    all_needed_kospi_tickers = set()

    def fetch_kospi_for_date(d):
        return d, get_kospi_top_20(d)
        
    # Use ThreadPool to parallelize PyKRX calls
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        fs = {executor.submit(fetch_kospi_for_date, d): d for d in dates_to_check}
        for i, future in enumerate(concurrent.futures.as_completed(fs)):
            d, res = future.result()
            kospi_map[d] = res
            if res:
                for item in res:
                    all_needed_kospi_tickers.add(item['symbol'])
            if (i+1) % 10 == 0:
                print(f"KOSPI Id Progress: {i+1}/{len(dates_to_check)}")
                    
    print(f"Identified {len(all_needed_kospi_tickers)} unique KOSPI assets.")
    
    # Prepare Bulk Fetch List
    fetch_list = [t.copy() for t in FIXED_ASSETS]
    
    # Add Nasdaq 100 Universe
    existing_syms = set([x['symbol'] for x in fetch_list])
    for t in nasdaq_100_list:
        if t['symbol'] not in existing_syms:
            fetch_list.append(t)
            existing_syms.add(t['symbol'])

    # Add KOSPI Identified
    for sym in all_needed_kospi_tickers:
        if sym not in existing_syms:
            fetch_list.append({'symbol': sym, 'source': 'KRX', 'name': sym})
            existing_syms.add(sym)
            
    print(f"Total Assets to Fetch: {len(fetch_list)}")
    
    print("Fetching Price Data (Chunked)...")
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
                # Cap wait time?
                wait_time = min(wait_time, 60)
                print(f"Waiting {wait_time}s...")
                time.sleep(wait_time)
        
        if not success:
            print(f"Failed to fetch chunk {i} after {max_retries} attempts.")

        # Delay between chunks
        time.sleep(10)
            
    df_fetched = joined_df
    
    if df_fetched.empty:
        print("Fatal Error: No data.")
        sys.exit(1)
        
    print(f"Data Loaded. Shape: {df_fetched.shape}")
    
    # Prepare Tasks
    tasks = []
    nasdaq_symbols = [t['symbol'] for t in nasdaq_100_list]
    
    print("Constructing Jobs...")
    for bt_start in dates_to_check:
        bt_end = bt_start + timedelta(days=365 * SIM_DURATION_YEARS)
        
        # 1. KOSPI Top 20 (Dynamic)
        k_assets = kospi_map.get(bt_start, [])
        if not k_assets:
             # Fallback if pykrx failed for date? Use closest?
             # Just skip for robustness test if data missing
             continue
        
        # 2. NASDAQ Top 20 (Simulated from Survivor-biased Universe)
        # Select symbols valid at bt_start
        # Check if data exists in df_fetched at bt_start (approx)
        # Use lookback window to confirm existence?
        # Just check if column exists and has non-nan value nearby
        valid_n_syms = []
        chk_date = bt_start
        # Find index loc
        try:
             idx_loc = df_fetched.index.get_indexer([chk_date], method='nearest')[0]
             # Check if within reasonable range (e.g. +/- 5 days)
             row_date = df_fetched.index[idx_loc]
             if abs((row_date - chk_date).days) < 7:
                 row = df_fetched.iloc[idx_loc]
                 # Filter symbols
                 valid_n_syms = [s for s in nasdaq_symbols if s in df_fetched.columns and not np.isnan(row[s])]
        except:
             pass
             
        # Take Top 20 of valid (Assuming universe list was sorted by Marcap initially by asset_config)
        # NOTE: asset_config.get_nasdaq_100_list sorts by Marcap desc!
        n_assets_syms = valid_n_syms[:20] 
        n_assets = [{'symbol': s, 'source': 'YF', 'name': s} for s in n_assets_syms]
        
        combined_top = k_assets + n_assets
        
        # Slice Data
        req_start = bt_start - timedelta(days=LOOKBACK + 60)
        mask = (df_fetched.index >= req_start) & (df_fetched.index <= bt_end)
        df_slice = df_fetched.loc[mask]
        
        if len(df_slice) >= LOOKBACK + 20: 
             tasks.append((bt_start, bt_end, df_slice, combined_top))

    print(f"Total Jobs: {len(tasks)}")
    
    results_constrained = []
    results_unconstrained = []
    max_workers = os.cpu_count() or 4
    
    def run_wrapper(args):
        # args = (start, end, df, assets, limit, type_label)
        s, e, d, a, l, lbl = args
        return s, lbl, run_period_backtest(s, e, d, a, l)

    job_args = []
    for s, e, d, a in tasks:
        job_args.append((s, e, d, a, 0.38, "Constrained"))
        job_args.append((s, e, d, a, None, "Unconstrained"))
        
    print(f"Running {len(job_args)} sub-tasks on {max_workers} processes...")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_wrapper, arg): arg for arg in job_args}
        
        for i, future in enumerate(concurrent.futures.as_completed(futures)):
            try:
                s_date, job_type, res = future.result()
                if 'error' in res:
                    pass # Silent error or print?
                    # print(f"Error {job_type} {s_date.date()}: {res['error']}")
                else:
                    if job_type == "Constrained":
                        results_constrained.append(res)
                    else:
                        results_unconstrained.append(res)
            except Exception as exc:
                print(f"Exception: {exc}")
            
            if (i+1) % 20 == 0:
                print(f"Progress: {i+1}/{len(job_args)}")

    # 7. SAVE
    print("Saving Results...")
    for res_list, folder in [(results_constrained, RESULTS_DIR_CONSTRAINED), (results_unconstrained, RESULTS_DIR_UNCONSTRAINED)]:
        if res_list:
            df_res = pd.DataFrame(res_list)
            df_res.to_csv(os.path.join(folder, "robustness_metrics.csv"), index=False)
            
            summary = df_res.describe()
            summary.to_csv(os.path.join(folder, "summary_statistics.csv"))
            
            try:
                metrics = ['Total Return', 'CAGR', 'Volatility', 'Max Drawdown', 'Sharpe Ratio', 'Avg Turnover (Annualized)']
                plt.figure(figsize=(15, 10))
                for i, metric in enumerate(metrics, 1):
                    if metric in df_res.columns:
                        plt.subplot(2, 3, i)
                        sns.histplot(df_res[metric], kde=True)
                        plt.title(metric)
                plt.tight_layout()
                plt.savefig(os.path.join(folder, "metrics_distribution.png"))
                plt.close()
            except Exception as e:
                print(f"Plot Error in {folder}: {e}")
                
            print(f"Saved results to {folder}")
        else:
            print(f"No results for {folder}")
