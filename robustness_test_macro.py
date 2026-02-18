import os
import sys
import pandas as pd
import numpy as np
import scipy.optimize as sco
from datetime import datetime, timedelta
import collections
import yfinance as yf
from pykrx import stock
import time

# Import custom engines
import ml_feature_engine as mle
import ml_model_engine as mme
import bl_engine as ble
from database_manager import DatabaseManager
from universe_manager import UniverseManager
import sector_utils as su
from fetch_macro import fetch_macro_indicators

# --- Helper Optimization ---
def optimize_portfolio_bl(mu, cov_matrix, risk_free_rate=0.035):
    """
    Optimizes portfolio weights given explicit Mu and Cov.
    """
    n_assets = len(mu)
    assets = mu.index.tolist()
    
    constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
    bounds = tuple((0, 1) for _ in range(n_assets))
    init_guess = np.array([1/n_assets] * n_assets)
    
    def neg_sharpe(weights):
        p_ret = np.sum(mu.values * weights)
        p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix.values, weights)))
        if p_vol == 0: return 0
        return -(p_ret - risk_free_rate) / p_vol
        
    try:
        result = sco.minimize(neg_sharpe, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
        weights = result.x
    except:
        weights = np.array([1/n_assets] * n_assets)
        
    weights[weights < 0.0001] = 0.0
    weights /= np.sum(weights)
    return pd.Series(weights, index=assets)

# --- Data Fetcher ---
def ensure_data_available(db, tickers, start_date, end_date):
    """
    Checks if data exists in DB for tickers. If not (or not enough), fetches and saves.
    Uses Batch Download for YFinance to avoid rate limits.
    """
    
    # 1. Identify missing data
    # Loading all at once to check existence is heavy if list is huge.
    # But for ~200 tickers it's okay.
    # We want to check if data EXISTS in the range.
    # Simple check: db.get_last_date(ticker). If None or < end_date, fetch.
    
    # Ensure end_date is date object for comparison
    if hasattr(end_date, 'date'):
        end_date = end_date.date()
    
    missing_krx = []
    missing_yf = []
    
    for t in tickers:
        last_date = db.get_last_date(t)
        if last_date is None or last_date < end_date:
            if t.isdigit() and len(t) == 6:
                missing_krx.append(t)
            else:
                missing_yf.append(t)
                
    if not missing_krx and not missing_yf:
        return db.load_price_data(tickers, start_date, end_date)
        
    # 2. Fetch KRX (Individual)
    if missing_krx:
        # print(f"  Fetching {len(missing_krx)} KRX tickers...")
        start_str = start_date.strftime("%Y%m%d")
        end_str = end_date.strftime("%Y%m%d")
        for t in missing_krx:
            try:
                df = stock.get_market_ohlcv(start_str, end_str, t)
                if not df.empty and '종가' in df:
                    df = df[['종가']].rename(columns={'종가': 'Close'})
                    df.index = pd.to_datetime(df.index)
                    db.save_price_data(t, df['Close'])
                # Rate limit for KRX?
                time.sleep(0.1)
            except:
                pass

    # 3. Fetch YFinance (Batch)
    if missing_yf:
        print(f"  Batch Fetching {len(missing_yf)} YF tickers...")
        try:
            # Batch download
            batch_df = yf.download(missing_yf, start=start_date, end=end_date + timedelta(days=1), progress=False)
            
            if not batch_df.empty:
                # Handle Structure: 
                # If multiple tickers: columns are MultiIndex (Price, Ticker)
                # If single ticker: columns are (Price)
                
                if len(missing_yf) == 1:
                    t = missing_yf[0]
                    # Check columns
                    if isinstance(batch_df.columns, pd.MultiIndex):
                        # Should not happen for single list? YF behaviors vary.
                        pass
                    
                    if 'Adj Close' in batch_df.columns:
                        series = batch_df['Adj Close']
                    elif 'Close' in batch_df.columns:
                        series = batch_df['Close']
                    else:
                        series = pd.Series()
                        
                    if not series.empty:
                        db.save_price_data(t, series)
                else:
                    # Multiple Tickers -> MultiIndex (Price, Ticker)
                    # We want 'Adj Close' or 'Close'
                    
                    target_price = 'Adj Close'
                    if 'Adj Close' not in batch_df.columns.get_level_values(0):
                        target_price = 'Close'
                        
                    if target_price in batch_df.columns.get_level_values(0):
                        price_df = batch_df[target_price]
                        # Iterate columns (Tickers)
                        for t in price_df.columns:
                            series = price_df[t].dropna()
                            if not series.empty:
                                db.save_price_data(t, series)
            
        except Exception as e:
            # print(f"Batch download failed: {e}")
            pass
            
    # Reload
    return db.load_price_data(tickers, start_date, end_date)

# --- Main Robustness Test (Dynamic PIT) ---

def run_robustness_test_dynamic():
    print("--- Starting ML-BlackLitterman MACRO Model Test (2015-2026) ---")
    
    db = DatabaseManager()
    um = UniverseManager(db)
    
    # 1. Timeline Setup (User requested 2015 start)
    # We need data BEFORE 2015 for features.
    
    START_DATE = datetime(2014, 1, 1).date() # Fetch Start
    start_sim_date = datetime(2015, 6, 1).date() # Simulation Start (Trading)
    end_sim_date = datetime.now().date()
    rebalance_step_days = 60 # Bi-monthly rebalance
    
    # Generate rebalance schedule
    current_date = start_sim_date
    rebalance_dates = []
    while current_date < end_sim_date:
        rebalance_dates.append(current_date)
        current_date += timedelta(days=rebalance_step_days)
        
    # Clear old training data
    if os.path.exists("ml_results/dynamic_train.csv"):
        os.remove("ml_results/dynamic_train.csv")
        
    # Buffers
    training_data_buffer = [] # List of DataFrames (Labeled features from past)
    csv_columns = None # To ensure schema consistency
    
    # Performance Tracking
    portfolio_value = 1.0
    value_history = [1.0]
    date_history = [pd.to_datetime(start_sim_date)]
    current_weights = pd.Series(dtype=float)
    
    last_rebal_date = start_sim_date
    
    # PRE-FETCH NASDAQ SUPER POOL (Crucial for Dollar Volume sort in UniverseManager)
    # UniverseManager only selects assets with valid data.
    # We must ensure DB has data for the candidates.
    print("Pre-fetching NASDAQ Super Pool data...")
    from universe_manager import NASDAQ_SUPER_POOL
    ensure_data_available(db, NASDAQ_SUPER_POOL, START_DATE, end_sim_date)
    
    # Pre-fetch Macro Data
    # Even if rate limited, we try once.
    fetch_macro_indicators(START_DATE, end_sim_date)
    
    # MAIN LOOP
    total_steps = len(rebalance_dates)
    
    for i, rebal_date in enumerate(rebalance_dates):
        if i >= total_steps - 1: break
        
        next_rebal_date = rebalance_dates[i+1]
        print(f"\n[{i+1}/{total_steps}] Rebalancing: {rebal_date}...")
        
        # 1. Select Universe (PIT)
        # Using Liquidity (Trading Value) for KOSPI as well, matching Nasdaq logic.
        universe = um.get_investable_universe(rebal_date, top_k_kospi=100, top_k_nasdaq=100, kospi_metric='value')
        print(f"  Universe Size: {len(universe)}")
        if len(universe) < 5:
            print("  Universe too small. Skipping.")
            continue
            
        # 2. Fetch/Ensure Data (History for Features)
        # Lookback for Feature Generation
        feat_start = rebal_date - timedelta(days=400)
        
        # Ensure data exist
        input_prices = ensure_data_available(db, universe, feat_start, rebal_date)
        
        if input_prices.empty:
            print("  No price data.")
            continue
            
        # 3. Macro Features (NEW)
        # Fetch/Calc macro features ending at rebal_date
        macro_features = mle.calculate_macro_features(db, rebal_date)
        if macro_features.empty:
            # print("  Macro features empty (rate limit?). Proceeding without.")
            pass
            
        # 4. Feature Generation (X_t)
        # Identify sectors
        sector_map = {t: su.get_nasdaq_sector(t) for t in universe}
        
        # Generate Features for current_date
        features_t = mle.generate_features_for_period(input_prices, pd.Timestamp(rebal_date), sector_map, macro_df=macro_features)
        
        if features_t.empty:
            print("  Feature generation returned empty.")
            continue
            
        # 4. Training Data Accumulation
        training_data_buffer.append(features_t)
        
        labeled_data_list = []
        for feat_block in list(training_data_buffer):
            block_date = feat_block['date'].iloc[0]
            if isinstance(block_date, str): block_date = pd.to_datetime(block_date)
            
            target_date = block_date + timedelta(days=65) # Approx
            
            if pd.Timestamp(rebal_date) >= target_date:
                # We can label this block!
                assets_in_block = feat_block['ticker'].tolist()
                
                # Ensure labels data
                label_prices = ensure_data_available(db, assets_in_block, block_date, pd.Timestamp(rebal_date))
                
                if not label_prices.empty:
                    labeled_block = mle.prepare_labeled_data(label_prices, feat_block, block_date)
                    if not labeled_block.empty:
                        labeled_data_list.append(labeled_block)
                
                training_data_buffer.remove(feat_block)
        
        # Append to Train File
        if labeled_data_list:
            new_train_df = pd.concat(labeled_data_list)
            if csv_columns is None:
                csv_columns = new_train_df.columns.tolist()
            new_train_df = new_train_df.reindex(columns=csv_columns)
            
            if os.path.exists("ml_results/dynamic_train.csv"):
                new_train_df.to_csv("ml_results/dynamic_train.csv", mode='a', header=False, index=False)
            else:
                os.makedirs("ml_results", exist_ok=True)
                new_train_df.to_csv("ml_results/dynamic_train.csv", index=False)
                
        # 5. Model Training (Periodic)
        model = None
        if os.path.exists("ml_results/dynamic_train.csv"):
            # Check size without reading full?
            # Just read, file shouldn't be massive yet.
            try:
                full_train_df = pd.read_csv("ml_results/dynamic_train.csv")
                if len(full_train_df) > 500: # Min samples
                    feature_cols = mme.get_feature_cols(full_train_df)
                    full_train_df['date'] = pd.to_datetime(full_train_df['date'])
                    full_train_df.sort_values('date', inplace=True)
                    
                    split_idx = int(len(full_train_df) * 0.8)
                    train_split = full_train_df.iloc[:split_idx]
                    val_split = full_train_df.iloc[split_idx:]
                    
                    if len(train_split) > 100 and len(val_split) > 10:
                        model = mme.train_lgbm_ranker(train_split, val_split, feature_cols, 'target_rank')
            except Exception:
                pass
        
        # 6. Prediction
        target_weights_series = pd.Series(0.0, index=universe) # Default 0
        
        if model:
            feature_cols = mme.get_feature_cols(features_t)
            try:
                scores = mme.predict_ranking(model, features_t, feature_cols)
                features_t['pred_score'] = scores
                
                valid_preds = features_t[['ticker', 'pred_score']]
                valid_assets = valid_preds['ticker'].tolist()
                
                # Covariance History
                sub_prices = input_prices[valid_assets].iloc[-252:] 
                
                post_mu, post_cov = ble.get_bl_posterior(sub_prices, valid_preds)
                target_weights_sub = optimize_portfolio_bl(post_mu, post_cov)
                
                target_weights_series = target_weights_sub
                
            except Exception as e:
                # print(f"  Prediction/Opt Error: {e}")
                pass
            
        # 7. Simulate Period
        active_assets = target_weights_series[target_weights_series > 0].index.tolist()
        if not active_assets:
            # Fallback
            active_assets = ["SPY"] 
            target_weights_series = pd.Series([1.0], index=["SPY"])
            
        sim_prices = ensure_data_available(db, active_assets, rebal_date, next_rebal_date)
        
        if not sim_prices.empty and len(sim_prices) > 1:
            period_ret = sim_prices.pct_change().fillna(0)
            
            w_vec = target_weights_series.reindex(sim_prices.columns).fillna(0)
            daily_weighted = period_ret.dot(w_vec)
            
            cum_ret = (1 + daily_weighted).cumprod()
            chunk_vals = portfolio_value * cum_ret
            
            value_history.extend(chunk_vals.iloc[1:].tolist())
            date_history.extend(chunk_vals.index[1:].tolist())
            
            portfolio_value = chunk_vals.iloc[-1]
            
            print(f"  Period Return: {(cum_ret.iloc[-1]-1)*100:.2f}% | Portfolio: {portfolio_value:.2f}")

    # Results
    res_df = pd.DataFrame({'Portfolio Value': value_history}, index=date_history)
    res_df.to_csv("ml_results/dynamic_backtest_macro.csv")
    print(f"Backtest Complete. Total Return: {(portfolio_value-1)*100:.2f}%")

if __name__ == "__main__":
    run_robustness_test_dynamic()
