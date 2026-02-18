import yfinance as yf
import pandas as pd

def test_fundamentals(ticker):
    stock = yf.Ticker(ticker)
    
    print(f"Fetching financials for {ticker}...")
    
    try:
        # Quarterly financials
        income = stock.quarterly_income_stmt
        balance = stock.quarterly_balance_sheet
        cashflow = stock.quarterly_cashflow
        
        print("\n--- Income Statement (Head) ---")
        print(income.head())
        
        print("\n--- Balance Sheet (Head) ---")
        print(balance.head())
        
        # Check specific items for PER, PBR, ROE
        # PER: Need EPS (Diluted EPS)
        if 'Diluted EPS' in income.index:
            print("\nEPS Found:")
            print(income.loc['Diluted EPS'])
        elif 'Basic EPS' in income.index:
            print("\nBasic EPS Found:")
            print(income.loc['Basic EPS'])
            
        # PBR: Need Book Value (Total Stockholder Equity)
        # Price is separate.
        if 'Stockholders Equity' in balance.index:
             print("\nEquity Found:")
             print(balance.loc['Stockholders Equity'])
        elif 'Total Stockholder Equity' in balance.index:
             print("\nTotal Stockholder Equity Found:")
             print(balance.loc['Total Stockholder Equity'])

        # ROE: Net Income / Equity
        if 'Net Income' in income.index:
            print("\nNet Income Found:")
            print(income.loc['Net Income'])
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_fundamentals("AAPL")
    test_fundamentals("MSFT")
    # KR stock check?
    # test_fundamentals("005930.KS") 
