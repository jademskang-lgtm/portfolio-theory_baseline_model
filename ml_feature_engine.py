import pandas as pd
import numpy as np

# --- 1. Absolute Indicators ---

def calculate_rsi(series, window=14):
    """Calculates Relative Strength Index (RSI)."""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_absolute_indicators(df_price):
    """
    Calculates absolute technical indicators for a single asset.
    df_price: Series of prices (Close)
    """
    df = pd.DataFrame(index=df_price.index)
    df['close'] = df_price
    
    # 1. RSI (14)
    df['rsi_14'] = calculate_rsi(df['close'], 14)
    
    # 2. Moving Average Disparity (Price / MA)
    for w in [20, 60, 120]:
        ma = df['close'].rolling(window=w).mean()
        df[f'disparity_{w}'] = df['close'] / ma
        
    # 3. Momentum (Returns: 1m, 3m, 6m, 12m)
    for w in [20, 60, 120, 252]:
        df[f'mom_{w}'] = df['close'].pct_change(w)
        
    # 4. Volatility (Annualized Standard Deviation of Daily Returns)
    # Using 20d and 60d rolling volatility
    df['vol_20'] = df['close'].pct_change().rolling(20).std() * np.sqrt(252)
    df['vol_60'] = df['close'].pct_change().rolling(60).std() * np.sqrt(252)

    # Return features only (but we might need close later, so keep it for target calc outside)
    return df

# --- 2. Cross-Sectional Features (Z-Score & Rank) ---

def calculate_cross_sectional_features_for_date(features_df, current_date):
    """
    Calculates Z-scores and Ranks for a supplied Universe ON A SPECIFIC DATE.
    features_df: DataFrame with MultiIndex [date, ticker] or flat dataframe with 'date' col.
    """
    # Filter for current date
    # Usually passed features_df is ALREADY filtered for current date by caller loop.
    # But let's check.
    
    if 'date' in features_df.columns:
        day_df = features_df[features_df['date'] == current_date].copy()
    else:
        # Assuming index is date? No, index is usually ticker in single-step batch.
        # Let's assume input is DataFrame with Index=Ticker, containing features for THAT day.
        day_df = features_df.copy()
    
    if day_df.empty:
        return day_df

    features_to_zscore = [
        'rsi_14', 
        'disparity_20', 'disparity_60', 'disparity_120',
        'mom_20', 'mom_60', 'mom_120', 'mom_252',
        'vol_20', 'vol_60',
        'per', 'pbr', 'roe'
    ]
    
    # Check what columns exist
    available_features = [f for f in features_to_zscore if f in day_df.columns]
    
    if not available_features:
        return day_df

    # Z-Score and Rank Logic
    # Group by 'sector' if available
    
    # Helper for Z-score
    def zscore(x):
        if len(x) > 1 and x.std() > 0:
            return (x - x.mean()) / x.std()
        return pd.Series(0.0, index=x.index)

    # 1. Sector Z-Score
    if 'sector' in day_df.columns:
        for col in available_features:
            day_df[f'z_sector_{col}'] = day_df.groupby('sector')[col].transform(zscore).fillna(0)
    else:
         # Fallback to Universe Z-Score if no sector info
         pass
         
    # 2. Universe Z-Score & Rank
    for col in available_features:
        day_df[f'z_uni_{col}'] = zscore(day_df[col]).fillna(0)
        day_df[f'rank_{col}'] = day_df[col].rank(pct=True).fillna(0.5)
        
    # --- 3. Composite Fundamental Scores (User Request) ---
    # Value Score: Lower PER/PBR is better. So Negate indices.
    # We use Sector Z-scores if available, else Universe.
    
    # Check availability
    has_per = 'z_sector_per' in day_df.columns
    has_pbr = 'z_sector_pbr' in day_df.columns
    has_roe = 'z_sector_roe' in day_df.columns
    
    if has_per and has_pbr:
        # Value Score (Higher is Undervalued)
        day_df['value_score'] = -(day_df['z_sector_per'] + day_df['z_sector_pbr'])
    elif has_per:
        day_df['value_score'] = -day_df['z_sector_per']
    elif has_pbr:
        day_df['value_score'] = -day_df['z_sector_pbr']
    else:
        day_df['value_score'] = 0.0
        
    if has_roe:
        day_df['quality_score'] = day_df['z_sector_roe']
    else:
        day_df['quality_score'] = 0.0
        
    # Interaction: High Value AND High Quality
    day_df['val_qual_interaction'] = day_df['value_score'] + day_df['quality_score']
        
    return day_df

# --- 3. Main Processing Function (Batch / Single Step) ---

def generate_features_for_period(price_df, current_date, sector_map, macro_df=None, fundamental_df=None, lookback=300):
    """
    Generates features for a specific date using a lookback window.
    Designed for step-by-step simulation.
    
    price_df: Prices for the UNIVERSE of `current_date`.
              Should contain history up to `current_date`.
    """
    # 1. Filter History
    start_hist = current_date - pd.Timedelta(days=lookback)
    hist_prices = price_df.loc[start_hist:current_date]
    
    if hist_prices.empty:
        return pd.DataFrame()
        
    # 2. Calculate Absolute Features (Last Row only)
    # We define a helper that calcs entire series then takes last row.
    # Vectorized is fast enough for 300 days.
    
    row_list = []
    
    for ticker in getattr(hist_prices, 'columns', []): # Safety
        series = hist_prices[ticker].dropna()
        if len(series) < 60: continue # Min history
        
        # Calculate full history
        feat_df = calculate_absolute_indicators(series)
        
        # Take the row corresponding to `current_date` (or most recent)
        # feat_df index is Date
        if feat_df.empty: continue
        
        last_date = feat_df.index[-1]
        
        # Check staleness: Last available data must be recent (within 10 days)
        if (current_date - last_date).days > 10:
             continue
             
        # Use the last available row
        last_row = feat_df.iloc[[-1]].copy()
        last_row['ticker'] = ticker
        last_row['sector'] = sector_map.get(ticker, "Unknown")
        # We might want to preserve the ACTUAL date of data, or stamp with current_date?
        # For training alignment, using the Data Date (`last_date`) is more accurate.
        # But `calculate_cross_sectional` groups by... nothing, it processes the batch.
        # If we return rows with different dates, cross-sectional might be weird if market moved.
        # BUT, we are simulating "Action at current_date using latest info".
        # So we align them.
        last_row['date'] = current_date 
        row_list.append(last_row)
             
    if not row_list:
        return pd.DataFrame()
        
    day_features = pd.concat(row_list)
    
    # 3. Cross-Sectional (Z-Score)
    # This function expects Index=Date or 'date' col? 
    # calculate_cross_sectional_features_for_date usage: filtering by date.
    # Our day_features Index is `current_date` (DatetimeIndex).
    
    # Add 'date' column for easier handling
    # day_features['date'] = day_features.index  <-- REMOVED because row_list items already have 'date' = current_date
    if 'date' not in day_features.columns:
        day_features['date'] = day_features.index

    # --- MACRO FEATURE MERGE (Step 2 - NEW) ---
    if macro_df is not None and not macro_df.empty:
        # Check if current_date exists in macro_df
        if current_date in macro_df.index:
            macro_row = macro_df.loc[current_date]
            # Broadcast macro features to all tickers in this cross-section
            for col in macro_row.index:
                day_features[col] = macro_row[col]
        else:
            # Fallback: Forward fill from most recent macro data?
            # Or just NaN. If NaN, LightGBM handles it.
            # Ideally try to find nearest previous date.
             try:
                idx = macro_df.index.get_indexer([current_date], method='pad')[0]
                if idx != -1:
                    macro_row = macro_df.iloc[idx]
                    for col in macro_row.index:
                        day_features[col] = macro_row[col]
             except:
                 pass
                 
    # --- FUNDAMENTAL FEATURE MERGE (Step 3 - NEW) ---
    if fundamental_df is not None and not fundamental_df.empty:
        # fundamental_df expected to be Index=Date, Columns=... or MultiIndex?
        # Let's assume fundamental_df is passed as a SNAPSHOT for this date? 
        # Or full history?
        # If full history, filter. If snapshot (DataFrame with index=ticker), join.
        
        # We'll assume the caller passes a DataFrame with index=Ticker, cols=[per, pbr, roe]
        # containing the latest known values for each ticker.
        
        # Merge
        # day_features has 'ticker' column.
        # Ensure fundamental_df uses 'ticker' as KEY (if index is ticker).
        # And ensure 'date' column doesn't conflict.
        
        # If fundamental_df has 'date', drop or rename it.
        # We assume fundamental_df index is ticker.
        # But if it has 'date' column (from groupby().last()), it will create date_x/date_y.
        fund_to_merge = fundamental_df.copy()
        if 'date' in fund_to_merge.columns:
            fund_to_merge.rename(columns={'date': 'fund_date'}, inplace=True)
            
        day_features = day_features.merge(fund_to_merge, on='ticker', how='left')
        
    final_df = calculate_cross_sectional_features_for_date(day_features, current_date)
    
    return final_df

def calculate_macro_features(db, current_date, lookback=30):
    """
    Fetches raw macro data (^VIX, ^TNX, ^IRX) from DB ending at current_date,
    computes derived features (Vol Spike, Spread, Momentum),
    and returns a DataFrame (Index=Date) with these features.
    """
    start_date = current_date - pd.Timedelta(days=lookback + 20) # Buffer
    
    # Load raw
    vix = db.load_price_data(["^VIX"], start_date, current_date)
    tnx = db.load_price_data(["^TNX"], start_date, current_date)
    irx = db.load_price_data(["^IRX"], start_date, current_date)
    
    if vix.empty or tnx.empty or irx.empty:
        return pd.DataFrame()
        
    # Align
    df = pd.DataFrame(index=vix.index)
    df['VIX'] = vix['^VIX']
    
    # Join others (reindex to handle missing days)
    # TNX/IRX might have different trading days?
    df = df.join(tnx['^TNX']).join(irx['^IRX'])
    df.fillna(method='ffill', inplace=True)
    
    # Feature Engineering
    # 1. Volatility Spike: VIX / SMA_5(VIX)
    df['vix_sma_5'] = df['VIX'].rolling(5).mean()
    df['macro_vol_spike'] = df['VIX'] / df['vix_sma_5']
    
    # 2. Yield Spread: 10Y - 13W (approx 2Y proxy if wanted, user asked 10y-2y but supplied IRX/TNX)
    # User said ^IRX (13 week) is proxy for 2Y?
    # Actually ^IRX is 13 week. 2Y is ^FVX.
    # User requested: "^IRX (2년물 대용으로 사용 요청)" -> consistent with request.
    df['macro_yield_spread'] = df['^TNX'] - df['^IRX']
    
    # 3. Macro Momentum (5 days change)
    for col in ['VIX', '^TNX', '^IRX']:
        df[f'macro_mom_5_{col}'] = df[col].pct_change(5)
        
    # Return features only (drop raw if needed, but keeping might be useful)
    # We mainly need the *last row* corresponding to current_date for the simulation step.
    # But this function might return the whole history chunk.
    return df.iloc[[-1]] # Return last row as DataFrame

def prepare_labeled_data(price_df, features_df, current_date, prediction_horizon=60):
    """
    Attaches FUTURE targets (labeling) to the features.
    
    features_df: The feature row generated at `current_date`.
    price_df: Full price history (including FUTURE relative to current_date).
    
    Used for TRAINING generation.
    """
    target_date = current_date + pd.Timedelta(days=prediction_horizon * 1.5) # Approx bounds
    # We need price at t+60.
    
    # Helper to find future price
    # We can pass the full price matrix.
    
    labeled_rows = []
    
    for _, row in features_df.iterrows():
        ticker = row['ticker']
        if ticker not in price_df.columns: continue
        
        # Price at t
        try:
            p_t = price_df[ticker].loc[current_date]
        except KeyError:
            continue
            
        # Price at t+N
        # Find index location of current_date
        # We assume price_df index is sorted
        # Use integer location to shift reliably by trading days
        try:
            # explicit lookup validation
            dates = price_df.index
            loc_t = dates.get_loc(current_date)
            loc_target = loc_t + prediction_horizon
            
            if loc_target < len(dates):
                p_target = price_df[ticker].iloc[loc_target]
                
                # Check NaNs
                if pd.isna(p_t) or pd.isna(p_target): continue
                
                ret = (p_target / p_t) - 1.0
                
                # Assign to row
                row['fwd_ret_60d'] = ret
                labeled_rows.append(row)
        except (KeyError, IndexError):
            continue
            
    if not labeled_rows:
        return pd.DataFrame()
        
    result_df = pd.DataFrame(labeled_rows)
    
    # Calc Sector Mean Return for Target
    if 'sector' in result_df.columns and 'fwd_ret_60d' in result_df.columns:
        result_df['sector_fwd_ret_mean'] = result_df.groupby('sector')['fwd_ret_60d'].transform('mean')
        result_df['target_excess_return'] = result_df['fwd_ret_60d'] - result_df['sector_fwd_ret_mean']
        result_df['target_rank'] = result_df['fwd_ret_60d'].rank(pct=True)
        
    return result_df
