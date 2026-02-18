import pandas as pd
import numpy as np

def calculate_metrics(df):
    df['date'] = pd.to_datetime(df.index)
    df = df.sort_values('date')
    df.set_index('date', inplace=True)
    
    # Daily Returns
    df['daily_ret'] = df['Portfolio Value'].pct_change().fillna(0)
    
    # Total Return
    total_return = (df['Portfolio Value'].iloc[-1] / df['Portfolio Value'].iloc[0]) - 1
    
    # CAGR
    days = (df.index[-1] - df.index[0]).days
    cagr = (df['Portfolio Value'].iloc[-1] / df['Portfolio Value'].iloc[0]) ** (365/days) - 1
    
    # Volatility (Annualized)
    volatility = df['daily_ret'].std() * np.sqrt(252)
    
    # Sharpe Ratio (assuming 0 risk-free for simplicity or constant)
    sharpe = (df['daily_ret'].mean() / df['daily_ret'].std()) * np.sqrt(252) if df['daily_ret'].std() != 0 else 0
    
    # MDD
    rolling_max = df['Portfolio Value'].cummax()
    drawdown = (df['Portfolio Value'] - rolling_max) / rolling_max
    mdd = drawdown.min()
    
    return total_return, cagr, volatility, sharpe, mdd

def generate_markdown_report():
    # Load Data
    try:
        df = pd.read_csv('ml_results/dynamic_backtest_macro.csv', index_col=0)
    except FileNotFoundError:
        print("Error: Backtest CSV not found.")
        return

    total_ret, cagr, vol, sharpe, mdd = calculate_metrics(df)
    
    # Feature Importance Summary
    top_features = []
    try:
        fi_df = pd.read_csv('ml_results/feature_importance.csv')
        # Aggregate importance by feature
        fi_agg = fi_df.groupby('feature')['importance'].sum().sort_values(ascending=False)
        top_features = fi_agg.head(5).index.tolist()
        top_features_str = ", ".join(top_features)
    except Exception as e:
        top_features_str = "N/A (Could not load feature importance)"

    markdown_content = f"""# Portfolio Robustness Test Report (Macro Model)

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
- **Strategy**: ML-Enhanced Black-Litterman Allocation with Macro Features
- **Period**: {df.index[0]} to {df.index[-1]}
"""
    
    with open('robustness_report_macro.md', 'w', encoding='utf-8') as f:
        f.write(markdown_content)
    
    print("Report generated: robustness_report_macro.md")

if __name__ == "__main__":
    generate_markdown_report()
