import pandas as pd
import numpy as np
import lightgbm as lgb
from datetime import datetime, timedelta

# --- Configuration ---
LGBM_PARAMS = {
    'objective': 'lambdarank',
    'metric': 'ndcg',
    'boosting_type': 'gbdt',
    'n_estimators': 100,  # Conservative
    'learning_rate': 0.05,
    'num_leaves': 31,
    'max_depth': 4,       # Prevent overfitting
    'min_child_samples': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
    'n_jobs': -1,
    'verbose': -1
}

TARGET_COL = 'target_rank' # or target_excess_return
# Note: For lambdarank, target should be relevance (higher better).
# Rank (0-1) is good. Excess Return is also fine but might need scaling or binning?
# Lambdarank works with float targets in LightGBM, essentially pairwise loss.

def get_feature_cols(df):
    """Exclude non-feature columns."""
    exclude = ['date', 'ticker', 'sector', 'close', 
               'fwd_ret_60d', 'sector_fwd_ret_mean', 
               'target_excess_return', 'target_rank', 'prediction_score']
    
    return [c for c in df.columns if c not in exclude]

def train_lgbm_ranker(train_df, val_df, feature_cols, target_col):
    """
    Trains a single LGBM Ranker model.
    """
    # Sort by date (query groups requirement)
    train_df = train_df.sort_values(by='date')
    val_df = val_df.sort_values(by='date')
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    # Convert to integer bins for lambdarank (0-4 Quintiles)
    # Assuming target is 0.0-1.0 rank
    y_train = (y_train * 4.99).astype(int)
    
    # Groups: number of items per date
    q_train = train_df.groupby('date')['date'].count().to_numpy()
    
    X_val = val_df[feature_cols]
    y_val = val_df[target_col]
    y_val = (y_val * 4.99).astype(int)
    
    q_val = val_df.groupby('date')['date'].count().to_numpy()
    
    model = lgb.LGBMRanker(**LGBM_PARAMS)
    
    # Fit
    # Categorical features support? We have 'sector' but we didn't encod it yet.
    # It's better to NOT stick 'sector' string in unless we encode it.
    # We Z-scored by sector, so sector info is implicit.
    
    callbacks = [
        lgb.early_stopping(stopping_rounds=20, verbose=False),
        lgb.log_evaluation(period=0) # Silet
    ]
    
    model.fit(
        X_train, y_train,
        group=q_train,
        eval_set=[(X_val, y_val)],
        eval_group=[q_val],
        callbacks=callbacks
    )
    
    return model

def predict_ranking(model, test_df, feature_cols):
    """
    Predicts scores for test data.
    """
    if test_df.empty:
        return np.array([])
        
    X_test = test_df[feature_cols]
    return model.predict(X_test)

def train_walk_forward_ranking(full_data, train_window_years=3, test_window_months=1):
    """
    Walk-forward validation and prediction.
    Train on [t - train_window, t], Predict for [t, t + test_window].
    Step size = test_window.
    """
    full_data = full_data.sort_values('date')
    dates = np.sort(full_data['date'].unique())
    
    start_date = dates[0]
    end_date = dates[-1]
    
    # We need at least train_window years of data before first prediction
    min_train_days = train_window_years * 365
    first_test_date = pd.to_datetime(start_date) + timedelta(days=min_train_days)
    
    print(f"Data Start: {start_date}, First Test Date: {first_test_date}")
    
    feature_cols = get_feature_cols(full_data)
    target_col = TARGET_COL
    
    predictions = []
    importances = []
    
    # Loop
    current_date = first_test_date
    
    while current_date < end_date: # We need to predict UNTIL the end (even if target is NaN)
        # Define Train / Val / Test periods
        # Train: [current - 3y, current - 2m] (Lag for target availability? No, we use 'target' column which is aligned)
        # Note: If target is "Next 60d Return", we only know it 60d later.
        # So we can only train on data up to (current_date - 60d).
        # We need to account for GAP.
        
        # Train End: Current - 60 days (approx 2 months)
        train_end_date = current_date - timedelta(days=60)
        train_start_date = train_end_date - timedelta(days=train_window_years * 365)
        
        # Test End
        next_date = current_date + timedelta(days=test_window_months * 30)
        
        # Filter Data
        # Training Data: Target must be KNOWN (non-NaN)
        train_mask = (full_data['date'] >= train_start_date) & (full_data['date'] <= train_end_date) & (full_data[target_col].notna())
        train_df = full_data[train_mask]
        
        # Validate on last 20% of train or last 3 months
        # Let's use last 3 months of training set as validation to prevent overfitting
        if len(train_df) > 0:
            val_start = train_df['date'].max() - timedelta(days=90)
            val_mask = train_df['date'] > val_start
            
            val_df = train_df[val_mask]
            train_sub_df = train_df[~val_mask]
            
            if len(train_sub_df) < 100 or len(val_df) < 10:
                # Not enough data
                pass
            else:
                # TRAIN
                model = train_lgbm_ranker(train_sub_df, val_df, feature_cols, target_col)
                
                # STORE IMPORTANCE (Once per loop? or Average?)
                # Just store the last one or accumulate
                imp = pd.DataFrame({
                    'feature': feature_cols,
                    'importance': model.feature_importances_,
                    'date': current_date
                })
                importances.append(imp)
                
                # PREDICT (Test Window)
                # Prediction Window: [current_date, next_date)
                test_mask = (full_data['date'] >= current_date) & (full_data['date'] < next_date)
                test_df = full_data[test_mask].copy()
                
                if not test_df.empty:
                    scores = predict_ranking(model, test_df, feature_cols)
                    test_df['pred_score'] = scores
                    
                    # Store Results
                    predictions.append(test_df[['date', 'ticker', 'pred_score']])
                    
        # Feature: Progress
        # print(f"Processed window starting {current_date.date()}...")
        
        current_date = next_date

    if not predictions:
        return pd.DataFrame(), pd.DataFrame()
        
    all_preds = pd.concat(predictions, ignore_index=True)
    all_imps = pd.concat(importances, ignore_index=True) if importances else pd.DataFrame()
    
    return all_preds, all_imps

