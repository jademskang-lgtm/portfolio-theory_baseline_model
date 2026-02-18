import pandas as pd
from pykrx import stock

tickers = stock.get_market_ticker_list(market="KOSPI") + stock.get_market_ticker_list(market="KOSDAQ")
data = []
for ticker in tickers:
    name = stock.get_market_ticker_name(ticker)
    data.append({'Code': ticker, 'Name': name})

df = pd.DataFrame(data)
target_names = [
    "삼성전자", "SK하이닉스", "현대차", "기아", 
    "LG에너지솔루션", "삼성SDI", "삼성바이오로직스", "셀트리온", 
    "KB금융", "신한지주", "NAVER", "카카오", 
    "HD현대중공업", "삼성중공업", "CJ제일제당", "삼양식품", 
    "한화에어로스페이스", "LIG넥스원", "SK이노베이션", "S-Oil", 
    "현대건설", "삼성물산", "SK텔레콤", "KT"
]

print("Found Tickers:")
for name in target_names:
    matches = df[df['Name'] == name]
    if not matches.empty:
        print(f"{name}: {matches.iloc[0]['Code']}")
    else:
        print(f"{name}: NOT FOUND")
