import pandas as pd

def get_kr_stock_list():
    """Returns a curated list of Korean stocks by industry."""
    data = {
        'Code': [
            '005930', '000660', # 반도체: 삼성전자, SK하이닉스
            '005380', '000270', # 자동차: 현대차, 기아
            '373220', '006400', # 2차전지: LG에너지솔루션, 삼성SDI
            '207940', '068270', # 바이오: 삼성바이오로직스, 셀트리온
            '105560', '055550', # 금융: KB금융, 신한지주
            '035420', '035720', # 인터넷/플랫폼: NAVER, 카카오
            '329180', '010140', # 조선: HD현대중공업, 삼성중공업
            '097950', '003230', # 식품/음료: CJ제일제당, 삼양식품
            '012450', '079550', # 방산: 한화에어로스페이스, LIG넥스원
            '096770', '010950', # 에너지/화학: SK이노베이션, S-Oil
            '000720', '028260', # 건설/인프라: 현대건설, 삼성물산
            '017670', '030200', # 통신: SK텔레콤, KT
        ],
        'Name': [
            '삼성전자', 'SK하이닉스',
            '현대차', '기아',
            'LG에너지솔루션', '삼성SDI',
            '삼성바이오로직스', '셀트리온',
            'KB금융', '신한지주',
            'NAVER', '카카오',
            'HD현대중공업', '삼성중공업',
            'CJ제일제당', '삼양식품',
            '한화에어로스페이스', 'LIG넥스원',
            'SK이노베이션', 'S-Oil',
            '현대건설', '삼성물산',
            'SK텔레콤', 'KT'
        ],
        'Industry': [
            '반도체', '반도체',
            '자동차', '자동차',
            '2차전지', '2차전지',
            '바이오', '바이오',
            '금융', '금융',
            '인터넷/플랫폼', '인터넷/플랫폼',
            '조선', '조선',
            '식품/음료', '식품/음료',
            '방산', '방산',
            '에너지/화학', '에너지/화학',
            '건설/인프라', '건설/인프라',
            '통신', '통신'
        ]
    }
    df = pd.DataFrame(data)
    df['Display'] = df['Industry'] + " | " + df['Name'] + " (" + df['Code'] + ")"
    return df[['Display', 'Code', 'Name']]

def get_us_stock_list():
    """Returns a curated list of US stocks by industry."""
    data = {
        'Symbol': [
            'NVDA', 'AAPL', # IT/반도체
            'MSFT', 'GOOGL', # 소프트웨어
            'JPM', 'BRK-B', # 금융
            'UNH', 'LLY', # 헬스케어
            'AMZN', 'WMT', # 소비재
            'XOM', 'CVX', # 에너지
            'RTX', 'LMT', # 항공/방산
            'PG', 'KO', # 필수소비재
            'ASML', 'AMAT', # 반도체 장비
            'NFLX', 'DIS', # 엔터/미디어
            'V', 'MA', # 결제/핀테크
            'NUE', 'FCX' # 철강/광물
        ],
        'Name': [
            'NVIDIA', 'Apple',
            'Microsoft', 'Alphabet',
            'JPMorgan', 'Berkshire Hathaway',
            'UnitedHealth', 'Eli Lilly',
            'Amazon', 'Walmart',
            'Exxon Mobil', 'Chevron',
            'RTX', 'Lockheed Martin',
            'Procter & Gamble', 'Coca-Cola',
            'ASML', 'Applied Materials',
            'Netflix', 'Disney',
            'Visa', 'Mastercard',
            'Nucor', 'Freeport-McMoRan'
        ],
        'Industry': [
            'IT/반도체', 'IT/반도체',
            '소프트웨어', '소프트웨어',
            '금융', '금융',
            '헬스케어', '헬스케어',
            '소비재', '소비재',
            '에너지', '에너지',
            '항공/방산', '항공/방산',
            '필수소비재', '필수소비재',
            '반도체 장비', '반도체 장비',
            '엔터/미디어', '엔터/미디어',
            '결제/핀테크', '결제/핀테크',
            '철강/광물', '철강/광물'
        ]
    }
    df = pd.DataFrame(data)
    df['Display'] = df['Industry'] + " | " + df['Symbol'] + " - " + df['Name']
    return df[['Display', 'Symbol', 'Name']]

import FinanceDataReader as fdr

def get_kospi_100_list():
    """
    Fetches KOSPI 100 tickers using FinanceDataReader.
    """
    try:
        # FDR 'KOSPI' listing usually provides 'Marcap'. Sort and take top 100.
        df = fdr.StockListing('KOSPI')
        if 'Marcap' in df.columns:
            df = df.sort_values(by='Marcap', ascending=False)
        
        top_100 = df.head(100).copy()
        top_100['Display'] = top_100['Name'] + " (" + top_100['Code'] + ")"
        return top_100
    except Exception as e:
        print(f"Error fetching KOSPI 100: {e}")
        return pd.DataFrame()

def get_nasdaq_100_list():
    """
    Fetches NASDAQ 100 tickers (approximated by top 100 Market Cap from NASDAQ listing).
    """
    try:
        df = fdr.StockListing('NASDAQ')
        if 'Marcap' in df.columns:
            df = df.sort_values(by='Marcap', ascending=False)
        
        top_100 = df.head(100).copy()
        top_100['Display'] = top_100['Name'] + " (" + top_100['Symbol'] + ")"
        return top_100
    except Exception as e:
        print(f"Error fetching NASDAQ 100: {e}")
        return pd.DataFrame()

# Label, Symbol, Source
indices_config = [
    # ("KOSPI Index", "1001", "KRX_INDEX"), # Temporarily Disabled
    # ("KOSDAQ Index", "2001", "KRX_INDEX"), # Temporarily Disabled
    ("S&P 500 Index (ETF)", "SPY", "YF"), 
    ("Gold (ETF)", "GLD", "YF"),
    ("Real Estate (US REITs)", "VNQ", "YF"),
    ("US Bond 10Y (ETF)", "IEF", "YF"),
    ("US Bond 20Y (ETF)", "TLT", "YF"),
]
