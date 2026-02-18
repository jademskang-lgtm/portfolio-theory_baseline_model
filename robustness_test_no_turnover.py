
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
RESULTS_DIR = "robustness_results_no_turnover"
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

# App Config
LOOKBACK = 252
REBALANCE_PERIOD = 20
OPTIMIZATION_PERIOD = 60
RF_RATE = 0.035
TURNOVER_LIMIT = None # Disabled
STRATEGY = "Max Sharpe"
RISK_MODEL = "Sample Covariance"

# --- WORKER FUNCTION ---
def run_period_backtest(start_date, end_date, df_slice_data):
    """
    Runs backtest for a specific period.
    Designed to run in a separate process.
    """
    # 1. SETUP MOCK (Local to process)
    st_mock = MagicMock()
    # Mock cache
    st_mock.cache_data = lambda func: func
    st_mock.secrets = {}
    st_mock.sidebar.checkbox.return_value = False
    
    # Mock Inputs
    st_mock.number_input.return_value = 252
    st_mock.date_input.return_value = datetime.now()
    st_mock.radio.return_value = "Adjust Period"
    st_mock.multiselect.return_value = []
    st_mock.sidebar.number_input.return_value = 252
    st_mock.sidebar.date_input.return_value = datetime.now()
    st_mock.sidebar.radio.return_value = "Adjust Period"
    st_mock.sidebar.multiselect.return_value = []

    # Columns/Layout
    def columns_mock(n=1, **kwargs):
        cols = []
        count = n if isinstance(n, int) else len(n)
        for _ in range(count):
            m = MagicMock()
            m.checkbox.return_value = False # Important: Prevent select_all from triggering
            cols.append(m)
        return cols

    st_mock.sidebar.columns.side_effect = columns_mock
    st_mock.columns.side_effect = columns_mock
    st_mock.tabs.return_value = [MagicMock() for _ in range(10)]
    st_mock.spinner.return_value.__enter__.return_value = None
    st_mock.empty.return_value = MagicMock()
    st_mock.session_state = {}
    
    # Selectbox/Radio
    def selectbox_mock(label, options, index=0, **kwargs):
        if options:
            if isinstance(index, int) and 0 <= index < len(options): return options[index]
            return options[0]
        return "MockOption"
    st_mock.selectbox.side_effect = selectbox_mock
    st_mock.sidebar.selectbox.side_effect = selectbox_mock
    st_mock.radio.side_effect = selectbox_mock
    st_mock.sidebar.radio.side_effect = selectbox_mock

    # Inject Mock
    sys.modules['streamlit'] = st_mock
    
    # Import App (Local)
    try:
        sys.path.append(os.getcwd())
        # Do not force reload module - reuse it for speed
        # if 'portpolio_base_wep' in sys.modules:
        #    del sys.modules['portpolio_base_wep'] 
        import portpolio_base_wep as app
        import statistics_engine
    except ImportError as e:
        return {'error': str(e)}

    # 2. PREPARE DATA
    # df_slice_data is already sliced roughly, but we need exact inputs for backtest
    # Need to calculate log returns
    try:
        returns_slice = statistics_engine.get_log_returns(df_slice_data)
        
        # 3. RUN BACKTEST
        res_df, weights_df, err, stats = app.backtest_portfolio(
            returns_slice,
            lookback=LOOKBACK,
            rebalance_period=REBALANCE_PERIOD,
            rf_rate=RF_RATE,
            strategy=STRATEGY,
            risk_model=RISK_MODEL,
            optimization_period=OPTIMIZATION_PERIOD,
            turnover_limit=TURNOVER_LIMIT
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
    # 1. SETUP MAIN MOCK (Just to load assets/fetch data initially)
    # We need to load data in main process once
    sys.path.append(os.getcwd())
    
    # Mock st for main process
    st_mock = MagicMock()
    st_mock.cache_data = lambda func: func
    st_mock.secrets = {}
    st_mock.sidebar.checkbox.return_value = False
    
    # Mock inputs for data fetch
    st_mock.number_input.return_value = 252 # Fix Main Process Import
    st_mock.date_input.return_value = datetime.now()
    st_mock.radio.return_value = "Exclude Asset" # Important!
    st_mock.sidebar.number_input.return_value = 252
    st_mock.sidebar.date_input.return_value = datetime.now()
    st_mock.sidebar.radio.return_value = "Exclude Asset"
    
    st_mock.sidebar.columns.side_effect = lambda n, **kwargs: [MagicMock() for _ in range(n)]
    st_mock.columns.side_effect = lambda n, **kwargs: [MagicMock() for _ in range(n)]
    st_mock.tabs.return_value = [MagicMock() for _ in range(10)]
    st_mock.spinner.return_value.__enter__.return_value = None
    st_mock.empty.return_value = MagicMock()
    st_mock.session_state = {}

    # Selectbox
    st_mock.selectbox.side_effect = lambda label, options, **kwargs: options[kwargs.get('index', 0)] if options else "Mock"
    st_mock.sidebar.selectbox.side_effect = lambda label, options, **kwargs: options[kwargs.get('index', 0)] if options else "Mock"

    sys.modules['streamlit'] = st_mock
    
    import asset_config
    import portpolio_base_wep as app # Main import
    
    # 2. DEFINITIONS
    print("Configuring Asset Universe...")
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
    
    # Try fetch (using Exclude Asset)
    df_fetched = app.fetch_price_data(ALL_ASSETS, FETCH_START, FETCH_END, mismatch_action="Exclude Asset")
    
    if df_fetched.empty:
        print("Fatal Error: No data fetched/loaded.")
        sys.exit(1)
        
    df_prices = df_fetched.dropna(axis=1, how='all').dropna()
    print(f"Data Ready. Shape: {df_prices.shape}")
    
    # 4. PREPARE JOBS
    SIM_DURATION_YEARS = 2
    start_date_cursor = datetime(2024, 2, 16)
    final_start_date = datetime(2015, 1, 16)
    
    tasks = []
    
    print("Scheduling Jobs...")
    while start_date_cursor >= final_start_date:
        bt_start = start_date_cursor
        bt_end = bt_start + timedelta(days=365 * SIM_DURATION_YEARS)
        
        # Prepare Data Slice for this Window
        # Need Lookback + Buffer
        req_start = bt_start - timedelta(days=LOOKBACK + 60)
        mask = (df_prices.index >= req_start) & (df_prices.index <= bt_end)
        df_slice = df_prices.loc[mask]
        
        if len(df_slice) >= LOOKBACK + 20:
             tasks.append((bt_start, bt_end, df_slice))
        
        # Move back 1 month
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
    
    # 5. EXECUTE PARALLEL
    results_list = []
    # Use ProcessPoolExecutor
    # Max workers = cpu_count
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
                    # print(f"[{i+1}/{len(tasks)}] Done {s_date.date()}")
                    results_list.append(res)
                    # Simple progress indicator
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
        
        # Summary & Plots
        summary = df_results.describe()
        summary_path = os.path.join(RESULTS_DIR, "summary_statistics.csv")
        summary.to_csv(summary_path)

        metrics = ['Total Return', 'CAGR', 'Volatility', 'Max Drawdown', 'Sharpe Ratio', 'Avg Turnover (Annualized)']
        plt.figure(figsize=(15, 10))
        for i, metric in enumerate(metrics, 1):
             if metric in df_results.columns:
                plt.subplot(2, 3, i)
                sns.histplot(df_results[metric], kde=True)
                plt.title(metric)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "metrics_distribution.png"))
        
        plt.close() # Free memory
    else:
        print("No successful results.")
