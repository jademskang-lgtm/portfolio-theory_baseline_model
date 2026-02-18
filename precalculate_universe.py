import pandas as pd
import numpy as np
import yfinance as yf
import FinanceDataReader as fdr
from pykrx import stock
from datetime import datetime, timedelta
import json
import time

from database_manager import DatabaseManager
from asset_config import get_kr_stock_list, get_us_stock_list, indices_config

def fetch_price_data_for_precalc(start_date, end_date):
    """
    Fetches adjusted close prices for ALL assets defined in asset_config.
    Updates the database with missing data.
    Returns the combined DataFrame.
    """
    db = DatabaseManager()
    
    # 1. Gather all assets
    kr_stocks = get_kr_stock_list()
    us_stocks = get_us_stock_list()
    
    all_tickers = []
    
    # KR Stocks
    for _, row in kr_stocks.iterrows():
        all_tickers.append({'symbol': row['Code'], 'source': 'KRX', 'name': row['Name']})
        
    # US Stocks
    for _, row in us_stocks.iterrows():
        all_tickers.append({'symbol': row['Symbol'], 'source': 'YF', 'name': row['Name']})
        
    # Indices
    for label, symbol, source in indices_config:
        all_tickers.append({'symbol': symbol, 'source': source, 'name': label})
        
    print(f"Starting data fetch for {len(all_tickers)} assets...")
    
    # Ensure start/end are datetime objects for comparison, but normalize to midnight
    if isinstance(start_date, datetime):
        start_date = start_date.replace(hour=0, minute=0, second=0, microsecond=0)
    else:
        start_date = datetime.combine(start_date, datetime.min.time())
        
    if isinstance(end_date, datetime):
        end_date = end_date.replace(hour=0, minute=0, second=0, microsecond=0)
    else:
        end_date = datetime.combine(end_date, datetime.min.time())
    
    str_start = start_date.strftime("%Y%m%d")
    str_end = end_date.strftime("%Y%m%d")
    
    for i, ticker_info in enumerate(all_tickers):
        symbol = ticker_info['symbol']
        source = ticker_info.get('source', 'AUTO')
        name = ticker_info.get('name', symbol)
        
        print(f"[{i+1}/{len(all_tickers)}] Checking {name} ({symbol})...")
        
        # Check last available date in DB
        last_db_date = db.get_last_date(symbol)
        
        fetch_start = start_date
        if last_db_date:
            # last_db_date is date, convert to datetime for arithmetic/comparison
            last_db_date_dt = datetime.combine(last_db_date, datetime.min.time())
            fetch_start = last_db_date_dt + timedelta(days=1)
            
        if fetch_start > end_date:
            continue
            
        print(f"   Fetching from {fetch_start.date()} to {end_date.date()}...")
        
        fetched_series = None
        try:
            # KRX via pykrx
            if source == 'KRX' or source == 'KRX_INDEX' or (str(symbol).isdigit() and len(str(symbol)) == 6):
                try:
                    curr_str_start = fetch_start.strftime("%Y%m%d")
                    # Index
                    if symbol in ['1001', '2001']: 
                         df = stock.get_index_ohlcv(curr_str_start, str_end, str(symbol))
                    # Stock
                    else:
                         df = stock.get_market_ohlcv(curr_str_start, str_end, symbol)
                    
                    if not df.empty:
                        fetched_series = df['종가']
                        fetched_series.index.name = 'Date'
                        # Sleep to avoid rate limits
                        time.sleep(0.5)
                except Exception as e:
                    print(f"   KRX Error: {e}")

            # US/Global via yfinance
            if fetched_series is None: 
                try:
                    # yfinance
                    df = yf.download(symbol, start=fetch_start, end=end_date + timedelta(days=1), progress=False)
                    if not df.empty:
                        if isinstance(df.columns, pd.MultiIndex):
                             fetched_series = df['Adj Close'][symbol] if 'Adj Close' in df else df['Close'][symbol]
                        else:
                            fetched_series = df['Adj Close'] if 'Adj Close' in df else df['Close']
                except Exception as e:
                    print(f"   YF Error: {e}")
                
                # Fallback to FDR
                if fetched_series is None:
                    try:
                        df = fdr.DataReader(symbol, fetch_start, end_date)
                        if not df.empty:
                            fetched_series = df['Adj Close'] if 'Adj Close' in df else df['Close']
                    except Exception as e:
                        print(f"   FDR Error: {e}")
            
        except Exception as e:
             print(f"   General Error: {e}")
            
        # Save to DB
        if fetched_series is not None and not fetched_series.empty:
            fetched_series.index = pd.to_datetime(fetched_series.index)
            db.save_price_data(symbol, fetched_series)
            print(f"   Saved {len(fetched_series)} records.")
        else:
            print("   No new data found.")

    # Load Combined Data from DB
    print("Loading all data from DB...")
    symbols_to_load = [t['symbol'] for t in all_tickers]
    df_db = db.load_price_data(symbols_to_load, start_date, end_date)
    
    if df_db.empty:
        return pd.DataFrame()
        
    # Rename Columns
    symbol_to_name = {t['symbol']: t.get('name', t['symbol']) for t in all_tickers}
    df_db.rename(columns=symbol_to_name, inplace=True)
    
    # Align Data
    df_aligned = df_db.ffill()
    
    # Drop rows with ALL NaNs (shouldn't happen with correct query, but safe)
    df_aligned = df_aligned.dropna(how='all')
    
    # We might want to keep the data even if some assets are missing at start
    # But for correlation/cov, we typically need a common period.
    # Strategy: Drop rows where > 50% assets are missing, then fillna(0) or dropna?
    # Better: Dropna to get common period for "Static" analysis.
    df_aligned_common = df_aligned.dropna()
    print(f"Aligned Data Shape: {df_aligned_common.shape}")
    
    return df_aligned_common

def perform_calculations(df, risk_free_rate=0.035):
    """
    Calculates statistical matrices and metrics.
    """
    print("Calculating metrics...")
    
    daily_returns = df.pct_change().dropna()
    
    # 1. Correlation Matrix
    corr_matrix = daily_returns.corr()
    
    # 2. Covariance Matrix (Annualized)
    cov_matrix = daily_returns.cov() * 252
    
    # 3. Annualized Returns
    mean_returns = daily_returns.mean() * 252
    
    # 4. Annualized Volatility
    volatility = daily_returns.std() * np.sqrt(252)
    
    # 5. Sharpe Ratio
    sharpe = (mean_returns - risk_free_rate) / volatility
    
    results = {
        'correlation': corr_matrix.to_json(date_format='iso'),
        'covariance': cov_matrix.to_json(date_format='iso'),
        'returns': mean_returns.to_json(date_format='iso'),
        'volatility': volatility.to_json(date_format='iso'),
        'sharpe': sharpe.to_json(date_format='iso'),
        'last_date': df.index[-1].strftime("%Y-%m-%d"),
        'assets': list(df.columns)
    }
    
    return results

def main():
    # Define range: e.g. last 3 years
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*3)
    
    print(f"Running Pre-calculation from {start_date.date()} to {end_date.date()}")
    
    df = fetch_price_data_for_precalc(start_date, end_date)
    
    if df.empty:
        print("Error: No data fetched.")
        return

    results = perform_calculations(df)
    
    # Store in DB
    db = DatabaseManager()
    
    # We store each component separately or as a big blob?
    # Separately might be better for selective loading, but key-value structure allows whatever.
    # Let's store "universe_stats" as one big JSON object or separate keys.
    # Implementation plan said "save_precalc(key, data_json)".
    
    print("Saving to DB...")
    db.save_precalc('universe_correlation', results['correlation'])
    db.save_precalc('universe_covariance', results['covariance'])
    db.save_precalc('universe_returns', results['returns'])
    db.save_precalc('universe_volatility', results['volatility'])
    db.save_precalc('universe_sharpe', results['sharpe'])
    db.save_precalc('universe_meta', json.dumps({
        'last_date': results['last_date'],
        'assets': results['assets'],
        'data_shape': df.shape
    }))
    
    print("Done!")

if __name__ == "__main__":
    main()
