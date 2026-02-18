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

# --- Risk Management Constants ---
TARGET_VOL = 0.18        # Target Volatility (18%)
SMA_WINDOW = 200         # Trend Filter (200-day SMA)
SAFE_CASH_RATIO = 0.5    # Cash Ratio in Bear Market (50%)
RISK_FREE_RATE = 0.035   # Cash Return (3.5%)

def apply_risk_management(w_bl, current_date, portfolio_returns_history, benchmark_price_series):
    """
    Apply risk management layer to Black-Litterman weights.
    """
    # 1. Volatility Targeting
    if len(portfolio_returns_history) > 20:
        recent_rets = portfolio_returns_history[-20:]
        realized_vol = np.std(recent_rets) * np.sqrt(252)
        if realized_vol > 0:
            vol_scale = min(1.0, TARGET_VOL / realized_vol)
        else:
            vol_scale = 1.0
    else:
        vol_scale = 1.0

    # 2. Trend Filter (SMA 200)
    # Ensure current_date is in index
    if current_date not in benchmark_price_series.index:
        # Fallback to nearest previous date
        try:
            loc = benchmark_price_series.index.get_indexer([current_date], method='pad')[0]
            if loc != -1:
                current_date = benchmark_price_series.index[loc]
        except:
            pass

    # Calculate SMA
    # We need history up to current_date.
    # To be efficient, we pre-calculate SMA outside or calculate on slice?
    # benchmark_price_series is full series.
    
    try:
        # Check if we have enough history for SMA
        if benchmark_price_series.index[0] > current_date - timedelta(days=300):
             market_signal = 1.0 # Not enough history
        else:
            # Locate current_date
            idx_loc = benchmark_price_series.index.get_loc(current_date)
            if idx_loc < SMA_WINDOW:
                market_signal = 1.0
            else:
                # Rolling calculation might be slow if repeated?
                # Just slice last 200 days ending at current_date
                history_slice = benchmark_price_series.iloc[idx_loc-SMA_WINDOW+1 : idx_loc+1]
                sma_val = history_slice.mean()
                current_price = benchmark_price_series.iloc[idx_loc]
                
                if current_price < sma_val:
                    market_signal = SAFE_CASH_RATIO
                else:
                    market_signal = 1.0
    except (KeyError, IndexError):
        market_signal = 1.0

    # 3. Final Weights
    exposure_scale = vol_scale * market_signal
    w_final = w_bl * exposure_scale
    cash_weight = 1.0 - w_final.sum()
    
    return w_final, cash_weight


# --- Helper Optimization (Same as macro) ---
def optimize_portfolio_bl(mu, cov_matrix, risk_free_rate=0.035):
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

def ensure_data_available(db, tickers, start_date, end_date):
    # (Same logic as before, omitting full code for brevity, but should implement or import)
    # We can reuse the logic or copy-paste. Since we can't import main script easily, copy-paste.
    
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
        
    if missing_krx:
        start_str = start_date.strftime("%Y%m%d")
        end_str = end_date.strftime("%Y%m%d")
        for t in missing_krx:
            try:
                df = stock.get_market_ohlcv(start_str, end_str, t)
                if not df.empty and '종가' in df:
                    df = df[['종가']].rename(columns={'종가': 'Close'})
                    df.index = pd.to_datetime(df.index)
                    db.save_price_data(t, df['Close'])
                time.sleep(0.1)
            except:
                pass

    if missing_yf:
        try:
            batch_df = yf.download(missing_yf, start=start_date, end=end_date + timedelta(days=1), progress=False)
            if not batch_df.empty:
                if len(missing_yf) == 1:
                    t = missing_yf[0]
                    col = 'Adj Close' if 'Adj Close' in batch_df.columns else 'Close'
                    if col in batch_df.columns:
                        db.save_price_data(t, batch_df[col])
                else:
                    target = 'Adj Close' if 'Adj Close' in batch_df.columns.get_level_values(0) else 'Close'
                    if target in batch_df.columns.get_level_values(0):
                        price_df = batch_df[target]
                        for t in price_df.columns:
                            db.save_price_data(t, price_df[t].dropna())
        except:
            pass
            
    return db.load_price_data(tickers, start_date, end_date)

# --- Main Robustness Test (Fundamental) ---

def run_robustness_test_fundamental():
    print("--- Starting ML-BlackLitterman FUNDAMENTAL Model Test (2015-2026) ---")
    
    db = DatabaseManager()
    um = UniverseManager(db)
    
    START_DATE = datetime(2014, 1, 1).date()
    start_sim_date = datetime(2015, 6, 1).date()
    end_sim_date = datetime.now().date()
    rebalance_step_days = 60
    
    current_date = start_sim_date
    rebalance_dates = []
    while current_date < end_sim_date:
        rebalance_dates.append(current_date)
        current_date += timedelta(days=rebalance_step_days)
        
    if os.path.exists("ml_results/fundamental_train.csv"):
        os.remove("ml_results/fundamental_train.csv")
        
    training_data_buffer = []
    csv_columns = None
    
    portfolio_value = 1.0
    value_history = [1.0]
    date_history = [pd.to_datetime(start_sim_date)]
    portfolio_returns_history = [] # For realized vol calculation
    
    print("Pre-fetching NASDAQ Super Pool data...")
    from universe_manager import NASDAQ_SUPER_POOL
    ensure_data_available(db, NASDAQ_SUPER_POOL, START_DATE, end_sim_date)
    
    # Load Benchmark (SPY) for SMA logic
    print("Loading SPY for Risk Management...")
    spy_data = ensure_data_available(db, ["SPY"], START_DATE, end_sim_date)
    if "SPY" in spy_data.columns:
        spy_prices = spy_data["SPY"]
    else:
        # Fallback?
        spy_prices = pd.Series()
    
    total_steps = len(rebalance_dates)
    
    for i, rebal_date in enumerate(rebalance_dates):
        if i >= total_steps - 1: break
        next_rebal_date = rebalance_dates[i+1]
        print(f"\n[{i+1}/{total_steps}] Rebalancing: {rebal_date}...")
        
        # 1. Universe
        universe = um.get_investable_universe(rebal_date, top_k_kospi=100, top_k_nasdaq=100)
        print(f"  Universe Size: {len(universe)}")
        if len(universe) < 5: continue
            
        # 2. Prices
        feat_start = rebal_date - timedelta(days=400)
        input_prices = ensure_data_available(db, universe, feat_start, rebal_date)
        if input_prices.empty: continue
            
        # 3. Fundamentals (NEW)
        # Load snapshot logic: Load range [rebal_date - 90 days, rebal_date] and take last
        f_start = rebal_date - timedelta(days=120)
        fund_data = db.load_fundamental_data(universe, f_start, rebal_date)
        
        fundamental_snapshot = pd.DataFrame()
        if not fund_data.empty:
            # Group by ticker take last
            fundamental_snapshot = fund_data.sort_values('date').groupby('ticker').last()
            # Columns: [date, per, pbr, roe] -> [per, pbr, roe] (date is consumed by last)
            # Valid Fundamental Data Check
            # print(f"  Fundamental Data Points: {len(fundamental_snapshot)}")
            
        # 4. Features
        sector_map = {t: su.get_nasdaq_sector(t) for t in universe}
        
        # Pass fundamental_df
        features_t = mle.generate_features_for_period(input_prices, pd.Timestamp(rebal_date), sector_map, 
                                                      fundamental_df=fundamental_snapshot)
        
        if features_t.empty: continue
            
        # 5. Training Data
        training_data_buffer.append(features_t)
        
        labeled_data_list = []
        for feat_block in list(training_data_buffer):
            block_date = feat_block['date'].iloc[0]
            if isinstance(block_date, str): block_date = pd.to_datetime(block_date)
            target_date = block_date + timedelta(days=65)
            
            if pd.Timestamp(rebal_date) >= target_date:
                assets_in_block = feat_block['ticker'].tolist()
                label_prices = ensure_data_available(db, assets_in_block, block_date, pd.Timestamp(rebal_date))
                if not label_prices.empty:
                    labeled_block = mle.prepare_labeled_data(label_prices, feat_block, block_date)
                    if not labeled_block.empty:
                        labeled_data_list.append(labeled_block)
                training_data_buffer.remove(feat_block)
                
        if labeled_data_list:
            new_train_df = pd.concat(labeled_data_list)
            if csv_columns is None: csv_columns = new_train_df.columns.tolist()
            new_train_df = new_train_df.reindex(columns=csv_columns)
            
            mode = 'a' if os.path.exists("ml_results/fundamental_train.csv") else 'w'
            header = not os.path.exists("ml_results/fundamental_train.csv")
            new_train_df.to_csv("ml_results/fundamental_train.csv", mode=mode, header=header, index=False)
            
        # 6. Model & Predict
        model = None
        if os.path.exists("ml_results/fundamental_train.csv"):
            try:
                full_train_df = pd.read_csv("ml_results/fundamental_train.csv")
                if len(full_train_df) > 500:
                    feature_cols = mme.get_feature_cols(full_train_df)
                    # Ensure new fundamental cols are detected by get_feature_cols 
                    # (it usually excludes ['date','ticker','target...'])
                    # So 'value_score', 'quality_score' etc should be included automatically.
                    
                    full_train_df['date'] = pd.to_datetime(full_train_df['date'])
                    full_train_df.sort_values('date', inplace=True)
                    split_idx = int(len(full_train_df) * 0.8)
                    train_split = full_train_df.iloc[:split_idx]
                    val_split = full_train_df.iloc[split_idx:]
                    
                    if len(train_split) > 100:
                        model = mme.train_lgbm_ranker(train_split, val_split, feature_cols, 'target_rank')
                        
                        # Save Feature Importance once at the end or periodically
                        if i == total_steps - 2: # Near end
                            imp = pd.DataFrame({
                                'feature': feature_cols,
                                'importance': model.feature_importance()
                            }).sort_values('importance', ascending=False)
                            imp.to_csv("ml_results/fundamental_feature_importance.csv", index=False)
            except Exception:
                pass
                
        target_weights_series = pd.Series(0.0, index=universe)
        cash_w = 0.0 # Initial Cash
        
        if model:
            feature_cols = mme.get_feature_cols(features_t)
            try:
                scores = mme.predict_ranking(model, features_t, feature_cols)
                features_t['pred_score'] = scores
                valid_preds = features_t[['ticker', 'pred_score']]
                valid_assets = valid_preds['ticker'].tolist()
                
                # --- FIX: Define sub_prices here ---
                sub_prices = input_prices[valid_assets].iloc[-252:]
                
                post_mu, post_cov = ble.get_bl_posterior(sub_prices, valid_preds)
                w_bl = optimize_portfolio_bl(post_mu, post_cov) # This returns pd.Series(index=tickers)
                
                # --- APPLY RISK MANAGEMENT ---
                if not spy_prices.empty:
                    w_final, cash_w = apply_risk_management(w_bl, 
                                                            pd.Timestamp(rebal_date), 
                                                            portfolio_returns_history, 
                                                            spy_prices)
                else:
                    w_final = w_bl
                    cash_w = 0.0
                    
                target_weights_series = w_final
                
            except Exception as e:
                # print(f"Optimization failed: {e}")
                pass
                
        # 7. Simulate (With Cash)
        active_assets = target_weights_series[target_weights_series > 0.0001].index.tolist()
        
        # If no active assets but we have cash?
        # If completely empty, default to SPY?
        if not active_assets and cash_w < 0.99:
             active_assets = ["SPY"]
             target_weights_series = pd.Series([1.0], index=["SPY"])
             cash_w = 0.0
             
        sim_prices = ensure_data_available(db, active_assets, rebal_date, next_rebal_date)
        
        if (not sim_prices.empty and len(sim_prices) > 1) or (cash_w > 0.99):
            # We need daily returns for active assets
            if not sim_prices.empty:
                asset_ret = sim_prices.pct_change().fillna(0)
                # Align weights
                w_vec = target_weights_series.reindex(asset_ret.columns).fillna(0)
                # Daily Asset Component Return
                daily_asset_ret = asset_ret.dot(w_vec)
            else:
                # All cash
                # Create dummy return series based on date range
                dates = pd.date_range(rebal_date, next_rebal_date)[1:] # Exclude start
                daily_asset_ret = pd.Series(0.0, index=dates)

            # Cash Component Return (Daily)
            daily_cash_ret = RISK_FREE_RATE / 252.0
            
            # Total Daily Return
            # We must ensure indexes match if sim_prices exists
            if not sim_prices.empty:
               daily_port_ret = daily_asset_ret + (cash_w * daily_cash_ret)
            else:
               # daily_asset_ret is a dummy Series of zeros
               daily_port_ret = daily_asset_ret + daily_cash_ret
               
            # Update History
            if not daily_port_ret.empty:
                cum_ret = (1 + daily_port_ret).cumprod()
                chunk_vals = portfolio_value * cum_ret
                
                value_history.extend(chunk_vals.tolist())
                date_history.extend(chunk_vals.index.tolist())
                portfolio_returns_history.extend(daily_port_ret.tolist())
                
                portfolio_value = chunk_vals.iloc[-1]

            
            print(f"  Period Return: {(cum_ret.iloc[-1]-1)*100:.2f}% | Portfolio: {portfolio_value:.2f} | Cash: {cash_w*100:.1f}%")

    res_df = pd.DataFrame({'Portfolio Value': value_history}, index=date_history)
    # Drop duplicates if any (rebalance dates might overlap)
    res_df = res_df[~res_df.index.duplicated(keep='first')]
    res_df.to_csv("ml_results/dynamic_backtest_fundamental.csv")
    print(f"Backtest Complete. Total Return: {(portfolio_value-1)*100:.2f}%")

if __name__ == "__main__":
    run_robustness_test_fundamental()
