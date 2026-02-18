import pandas as pd
import numpy as np

def calculate_metrics(df):
    df['date'] = pd.to_datetime(df.index)
    df = df.sort_values('date')
    df.set_index('date', inplace=True)
    
    # Daily Returns
    df['daily_ret'] = df['Portfolio Value'].pct_change().fillna(0)
    
    # Total Return
    total_ret = (df['Portfolio Value'].iloc[-1] / df['Portfolio Value'].iloc[0]) - 1
    
    # CAGR
    days = (df.index[-1] - df.index[0]).days
    if days > 0:
        cagr = (df['Portfolio Value'].iloc[-1] / df['Portfolio Value'].iloc[0]) ** (365/days) - 1
    else:
        cagr = 0
    
    # Volatility (Annualized)
    vol = df['daily_ret'].std() * np.sqrt(252)
    
    # Sharpe Ratio
    sharpe = (df['daily_ret'].mean() / df['daily_ret'].std()) * np.sqrt(252) if df['daily_ret'].std() != 0 else 0
    
    # MDD
    rolling_max = df['Portfolio Value'].cummax()
    drawdown = (df['Portfolio Value'] - rolling_max) / rolling_max
    mdd = drawdown.min()
    
    return total_ret, cagr, vol, sharpe, mdd

def generate_markdown_report():
    report_file = 'robustness_report_fundamental.md'
    try:
        df = pd.read_csv('ml_results/dynamic_backtest_fundamental.csv', index_col=0)
    except FileNotFoundError:
        print("Error: Backtest CSV not found.")
        return

    total_ret, cagr, vol, sharpe, mdd = calculate_metrics(df)
    
    # Feature Importance
    top_features_str = "N/A"
    try:
        fi_df = pd.read_csv('ml_results/fundamental_feature_importance.csv')
        fi_agg = fi_df.groupby('feature')['importance'].sum().sort_values(ascending=False)
        top_features = fi_agg.head(5).index.tolist()
        top_features_str = ", ".join(top_features)
    except Exception:
        pass

    markdown_content = f"""# Portfolio Robustness Test Report (Fundamental Model)

## 1. Performance Summary
| Metric | Value |
| :--- | :--- |
| **Total Return** | {total_ret*100:.2f}% |
| **CAGR** | {cagr*100:.2f}% |
| **Annualized Volatility** | {vol*100:.2f}% |
| **Sharpe Ratio** | {sharpe:.2f} |
| **Max Drawdown (MDD)** | {mdd*100:.2f}% |

## 2. Key Features
Based on the ML model's feature importance analysis, the top driving factors were:
**{top_features_str}**

## 3. Configuration
- **Universe**: Top 100 NASDAQ + Top 100 KOSPI (Dynamic Universe)
- **Strategy**: ML-Enhanced Black-Litterman Data Points with Fundamental Factors (PER, PBR, ROE)
- **Period**: {df.index[0]} to {df.index[-1]}
"""
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(markdown_content)
    
    print(f"Report generated: {report_file}")

if __name__ == "__main__":
    generate_markdown_report()
