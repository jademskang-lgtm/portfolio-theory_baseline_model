from pykrx import stock

def test_pykrx_fundamentals():
    print("Fetching KOSPI fundamentals for Samsung Electronics (005930)...")
    try:
        df = stock.get_market_fundamental_by_date("20200101", "20200110", "005930")
        print("\n--- Daily Fundamental Data (2020) ---")
        print(df.head())
        
        # Test full market fundamental for a day
        print("\nFetching Full Market Fundamentals (2020-01-02)...")
        market_df = stock.get_market_fundamental_by_ticker("20200102", market="KOSPI")
        print(market_df.head())
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_pykrx_fundamentals()
