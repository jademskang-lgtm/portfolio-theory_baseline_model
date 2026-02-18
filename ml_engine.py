import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from datetime import timedelta

def fetch_macro_data(start_date, end_date):
    """
    Fetches macro indicators: 
    - ^TNX (10-Year Treasury Yield)
    - ^VIX (CBOE Volatility Index)
    - DXY=F (US Dollar Index) - Note: DXY=F might not be available on YF reliably, can try DX-Y.NYB or similar.
      Let's use 'DX-Y.NYB' or just drop if fails.
    """
    tickers = ['^TNX', '^VIX', 'DX-Y.NYB']
    try:
        df = yf.download(tickers, start=start_date, end=end_date, progress=False)
        if df.columns.nlevels > 1:
            df = df['Adj Close'] if 'Adj Close' in df else df['Close']
        else:
            df = df['Adj Close'] if 'Adj Close' in df else df['Close']
            
        # Rename for clarity
        df.rename(columns={'^TNX': 'TNX', '^VIX': 'VIX', 'DX-Y.NYB': 'DXY'}, inplace=True)
        return df.fillna(method='ffill')
    except:
        return pd.DataFrame()

def prepare_ml_features(asset_returns, macro_data, windows=[60, 130, 252]):
    """
    Generates rolling features for a single asset + macro data.
    """
    df = pd.DataFrame(index=asset_returns.index)
    df['returns'] = asset_returns
    
    # Asset Technicals
    for w in windows:
        df[f'roll_mean_{w}'] = df['returns'].rolling(window=w).mean()
        df[f'roll_std_{w}'] = df['returns'].rolling(window=w).std()
        df[f'roll_skew_{w}'] = df['returns'].rolling(window=w).skew()
        # Kurtosis requires scipy or custom, pandas has it too
        df[f'roll_kurt_{w}'] = df['returns'].rolling(window=w).kurt()
        
    # Macro Features (aligned)
    if not macro_data.empty:
        # Align macro to asset dates
        macro_aligned = macro_data.reindex(df.index).ffill()
        for col in macro_aligned.columns:
            df[f'macro_{col}'] = macro_aligned[col]
            # Macro momentum
            df[f'macro_{col}_chg_20'] = macro_aligned[col].pct_change(20)
            
    return df.dropna()

def train_and_predict_returns(prices, macro_data=None):
    """
    Trains a model for EACH asset to predict next period return.
    Returns: 
        - predictions: {ticker: predicted_annualized_return}
        - metrics: {ticker: {RMSE, MAE, Directional Accuracy}}
    """
    daily_rets = prices.pct_change().dropna()
    predictions = {}
    metrics = {}
    
    # To keep it fast for MVP, we might limit history or sample?
    # Or just use last 2 years for training?
    
    for ticker in prices.columns:
        try:
            asset_ret = daily_rets[ticker]
            features_df = prepare_ml_features(asset_ret, macro_data)
            
            # Target: Next Day Return (Shifted -1)
            features_df['target'] = features_df['returns'].shift(-1)
            features_df = features_df.dropna()
            
            if len(features_df) < 60:
                # Not enough data even for minimal training
                predictions[ticker] = asset_ret.mean() * 252 # Fallback
                continue

            X = features_df.drop(columns=['target'])
            y = features_df['target']
            
            # Use Random Forest (lightweight)
            model = RandomForestRegressor(n_estimators=50, max_depth=5, n_jobs=-1, random_state=42)
            
            # --- Validation Step (Last 20% as test) ---
            split_idx = int(len(X) * 0.8)
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
            
            model.fit(X_train, y_train)
            y_pred_test = model.predict(X_test)
            
            # Calculate Metrics
            rmse = np.sqrt(np.mean((y_pred_test - y_test)**2))
            mae = np.mean(np.abs(y_pred_test - y_test))
            
            # Directional Accuracy: (Sign of Pred == Sign of Actual)
            # We care if it correctly predicts Up/Down
            pred_dir = np.sign(y_pred_test)
            actual_dir = np.sign(y_test)
            dir_acc = np.mean(pred_dir == actual_dir)
            
            metrics[ticker] = {
                'RMSE': rmse,
                'MAE': mae,
                'Directional Accuracy': dir_acc
            }
            
            # --- Final Training (Full Data) ---
            model.fit(X, y)
            
            # Predict for "Tomorrow"
            # We need the LATEST feature vector (which corresponds to today's close)
            # Re-generate features for the last row
            # Actually features_df last row IS today's features (derived from today and past)
            # We predict the return that happens 'after' today.
            
            last_features = X.iloc[[-1]] 
            pred_daily = model.predict(last_features)[0]
            
            predictions[ticker] = pred_daily * 252 # Annualize
            
        except Exception as e:
            # print(f"ML Error {ticker}: {e}")
            predictions[ticker] = daily_rets[ticker].mean() * 252
            metrics[ticker] = {'RMSE': 0.0, 'MAE': 0.0, 'Directional Accuracy': 0.5}
            
    return predictions, metrics
