import pandas as pd
import numpy as np
import yfinance as yf
from pykrx import stock
from database_manager import DatabaseManager
import time
from datetime import datetime, timedelta

class FundamentalFetcher:
    def __init__(self, db):
        self.db = db
        
    def fetch_and_save_fundamentals(self, tickers, start_date, end_date):
        print(f"Starting Fundamental Fetch for {len(tickers)} tickers...")
        
        # Split KR and US
        kr_tickers = [t for t in tickers if t.isdigit() and len(t) == 6]
        us_tickers = [t for t in tickers if not (t.isdigit() and len(t) == 6)]
        
        # 1. US Tickers (YFinance)
        # YFinance financials are limited (annual/quarterly, mostly recent).
        # We will try to fetch what's available and forward fill.
        
        print(f"Processing {len(us_tickers)} US tickers...")
        for i, t in enumerate(us_tickers):
            try:
                self._process_us_ticker(t, start_date, end_date)
            except Exception as e:
                # print(f"Failed US {t}: {e}")
                pass
            if i % 10 == 0: print(f"  US Progress: {i}/{len(us_tickers)}")
                
        # 2. KR Tickers (PyKRX)
        # PyKRX provides daily fundamental data (PER/PBR/DIV etc)
        # But fetching daily for 10 years for each ticker is heavy.
        # We will fetch by range for each ticker.
        print(f"Processing {len(kr_tickers)} KR tickers...")
        start_str = start_date.strftime("%Y%m%d")
        end_str = end_date.strftime("%Y%m%d")
        
        for i, t in enumerate(kr_tickers):
            try:
                # API limit safe
                time.sleep(0.5) 
                
                # get_market_fundamental_by_date returns: Date index, columns=[BPS, PER, PBR, EPS, DIV, DPS]
                df = stock.get_market_fundamental_by_date(start_str, end_str, t)
                
                if df.empty: continue
                
                # Columns might be Korean or English depending on version?
                # Usually: 'BPS', 'PER', 'PBR', 'EPS', ...
                # Map to lowercase
                df.columns = [c.upper() for c in df.columns]
                
                # Select required
                # We need per, pbr, roe. ROE isn't direct. ROE = PBR / PER * ?? 
                # Actually ROE = EPS / BPS * PBR/PER? 
                # ROE = PBR / PER * (EPS/EPS)? No.
                # ROE = PBR / PER * (Return)? 
                # PBR = Price / BPS
                # PER = Price / EPS
                # ROE = EPS / BPS = (Price/PER) / (Price/PBR) = PBR / PER
                # Yes, ROE = PBR / PER (roughly).
                
                cols_to_keep = []
                if 'PER' in df.columns: cols_to_keep.append('PER')
                if 'PBR' in df.columns: cols_to_keep.append('PBR')
                
                if not cols_to_keep: continue
                
                df_save = df[cols_to_keep].copy()
                df_save.columns = [c.lower() for c in df_save.columns]
                
                # Calc ROE derived
                if 'per' in df_save.columns and 'pbr' in df_save.columns:
                    # Avoid zero division
                    df_save['roe'] = df_save.apply(lambda row: row['pbr'] / row['per'] if row['per'] > 0 else 0, axis=1)
                else:
                    df_save['roe'] = 0.0
                    
                self.db.save_fundamental_data(t, df_save)
                
            except Exception as e:
                print(f"Failed KR {t}: {e}")
                pass
            
            if i % 5 == 0: print(f"  KR Progress: {i}/{len(kr_tickers)}")

    def _process_us_ticker(self, ticker, start_date, end_date):
        stock = yf.Ticker(ticker)
        
        # Fetch Quarterly
        # This is usually sparse.
        balance = stock.quarterly_balance_sheet
        income = stock.quarterly_income_stmt
        
        if balance.empty or income.empty:
            return

        # Transpose so Index=Date
        balance = balance.T
        income = income.T
        
        # Merge by index (Date)
        # They might not match perfectly, so outer join
        fin_df = balance.join(income, how='outer')
        fin_df.index = pd.to_datetime(fin_df.index)
        fin_df.sort_index(inplace=True)
        
        # Filter range (roughly) - YF often gives limited history.
        # We take what we have.
        
        # Extract fields
        # PER = Price / Diluted EPS
        # PBR = Price / Stockholders Equity (per share? No, need Price * Shares / Equity)
        # OR PBR = Market Cap / Equity
        # ROE = Net Income / Equity
        
        # We need DAILY price to calculate daily PER/PBR from quarterly financials?
        # A common approach:
        # Create a daily series of "Latest EPS", "Latest Equity", "Latest Net Income".
        # Then join with Daily Price to calc metrics.
        
        # 1. Create Daily Financials (Forward Fill)
        # Resample to daily
        full_idx = pd.date_range(start_date, end_date)
        daily_fin = fin_df.reindex(full_idx, method='ffill')
        
        # Get Daily Price from DB
        prices = self.db.load_price_data([ticker], start_date, end_date)
        if prices.empty: return
        
        price_series = prices[ticker]
        
        # Extract key lines (column names vary slightly in YF)
        # EPS
        eps_col = next((c for c in income.columns if 'Diluted EPS' in str(c) or 'Basic EPS' in str(c)), None)
        
        # Equity
        equity_col = next((c for c in balance.columns if 'Stockholders Equity' in str(c)), None)
        
        # Net Income
        ni_col = next((c for c in income.columns if 'Net Income' in str(c) and 'Continuous' not in str(c)), None) # Simplified
        if not ni_col:
             ni_col = next((c for c in income.columns if 'Net Income' in str(c)), None)
             
        # Shares (to convert Equity to BVPS if needed, or Market Cap)
        # YF balance sheet often has "Ordinary Shares Number"
        shares_col = next((c for c in balance.columns if 'Ordinary Shares Number' in str(c) or 'Share Issued' in str(c)), None)

        if not (eps_col and equity_col):
            return

        # Build DataFrame
        res = pd.DataFrame(index=price_series.index)
        res['price'] = price_series
        
        # Align financials
        # financial dates are usually report dates. Data becomes available AFTER report.
        # But for simplification, we use report date forward.
        # We map daily_fin validation
        
        # We can just join. daily_fin is already reindexed to daily range approx?
        # Actually reindex(method='ffill') can fill gaps properly.
        
        aligned_fin = fin_df.reindex(res.index, method='ffill')
        
        res['eps'] = aligned_fin[eps_col] if eps_col else np.nan
        res['equity'] = aligned_fin[equity_col] if equity_col else np.nan
        res['shares'] = aligned_fin[shares_col] if shares_col else np.nan
        res['net_income'] = aligned_fin[ni_col] if ni_col else np.nan
        
        # PER
        res['per'] = res['price'] / res['eps']
        
        # PBR = Price / (Equity / Shares) = Price * Shares / Equity
        if shares_col and equity_col:
            res['bps'] = res['equity'] / res['shares']
            res['pbr'] = res['price'] / res['bps']
        else:
            res['pbr'] = np.nan
            
        # ROE = Net Income / Equity
        # Note: Net Income is quarterly? 
        # Usually ROE is Annualized. Quarterly NI * 4 / Equity?
        # Or TTM NI. Yfinance gives TTM? No, quarterly.
        # Simple Proxy: Quarterly ROE * 4
        if ni_col and equity_col:
            res['roe'] = (res['net_income'] / res['equity']) * 4
        else:
            res['roe'] = np.nan
            
        # Save
        save_df = res[['per', 'pbr', 'roe']].dropna(how='all')
        self.db.save_fundamental_data(ticker, save_df)

if __name__ == "__main__":
    db = DatabaseManager()
    
    # Get all tickers from Prices table
    conn = db._get_connection()
    tickers = pd.read_sql("SELECT DISTINCT ticker FROM prices", conn)['ticker'].tolist()
    conn.close()
    
    fetcher = FundamentalFetcher(db)
    
    # Fetch from 2014 to now
    start_date = datetime(2014, 1, 1).date()
    end_date = datetime.now().date()
    
    fetcher.fetch_and_save_fundamentals(tickers, start_date, end_date)
