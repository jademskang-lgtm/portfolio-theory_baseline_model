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

def generate_comparison_report():
    report_file = 'risk_management_comparison_report.md'
    try:
        df_risk = pd.read_csv('ml_results/dynamic_backtest_fundamental.csv', index_col=0)
    except FileNotFoundError:
        print("Error: Risk Managed CSV not found.")
        return

    tr_r, cagr_r, vol_r, sharpe_r, mdd_r = calculate_metrics(df_risk)
    
    # Comparison Data (Hardcoded from previous run)
    base_stats = {
        "Total Return": 15.8633, # 1586.33%
        "CAGR": 0.3027,
        "Vol": 0.2503,
        "Sharpe": 1.19,
        "MDD": -0.3198
    }

    markdown_content = f"""# Risk Management Impact Analysis

## 1. Performance Comparison

| Metric | Pure Fundamental (Base) | Risk Managed (Vol Target + SMA) | Change |
| :--- | :--- | :--- | :--- |
| **Total Return** | {base_stats['Total Return']*100:.2f}% | {tr_r*100:.2f}% | {tr_r*100 - base_stats['Total Return']*100:.2f}%p |
| **CAGR** | {base_stats['CAGR']*100:.2f}% | {cagr_r*100:.2f}% | {cagr_r*100 - base_stats['CAGR']*100:.2f}%p |
| **Annualized Volatility** | {base_stats['Vol']*100:.2f}% | {vol_r*100:.2f}% | {vol_r*100 - base_stats['Vol']*100:.2f}%p |
| **Sharpe Ratio** | {base_stats['Sharpe']:.2f} | {sharpe_r:.2f} | {sharpe_r - base_stats['Sharpe']:.2f} |
| **Max Drawdown (MDD)** | {base_stats['MDD']*100:.2f}% | {mdd_r*100:.2f}% | {mdd_r*100 - base_stats['MDD']*100:.2f}%p |

## 2. Analysis
- **Goal**: Reduce volatility and drawdown using Volatility Targeting (Target 18%) and Trend Following (SMA 200).
- **Result**: 
    - **MDD**: {'Improved' if mdd_r > base_stats['MDD'] else 'Worsened'} from {base_stats['MDD']*100:.2f}% to {mdd_r*100:.2f}%.
    - **Volatility**: {'Reduced' if vol_r < base_stats['Vol'] else 'Increased'} from {base_stats['Vol']*100:.2f}% to {vol_r*100:.2f}%.
    - **Return Trade-off**: Total Return changed from {base_stats['Total Return']*100:.2f}% to {tr_r*100:.2f}%.

## 3. Configuration
- **Risk Management**:
    - **Target Volatility**: 18%
    - **Trend Filter**: SPY > SMA(200) -> 100% exposure, else 50% exposure (Cash Ratio 50%)
    - **Cash Return**: 3.5%
"""
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(markdown_content)
    
    print(f"Comparison Report generated: {report_file}")
    
    # Also print directly for quick check
    print("\n--- Quick Stats (Risk Managed) ---")
    print(f"Total Return: {tr_r*100:.2f}%")
    print(f"MDD: {mdd_r*100:.2f}%")

if __name__ == "__main__":
    generate_comparison_report()
