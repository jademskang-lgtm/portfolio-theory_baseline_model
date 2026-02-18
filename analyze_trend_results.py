import pandas as pd
import os

DIR = "robustness_results_trend_perfect_order"

def analyze():
    path = os.path.join(DIR, "summary_statistics.csv")
    if not os.path.exists(path):
        print(f"Missing {path}")
        return
        
    df = pd.read_csv(path)
    print(f"\n--- Trend Following (Perfect Order) Results ({len(df)} windows) ---")
    
    win_rate = (df['Total Return'] > 0).mean()
    mean_cagr = df['CAGR'].mean()
    mean_sharpe = df['Sharpe Ratio'].mean()
    mean_mdd = df['Max Drawdown'].mean()
    
    print(f"Win Rate: {win_rate:.2%}")
    print(f"Mean CAGR: {mean_cagr:.2%}")
    print(f"Mean Sharpe: {mean_sharpe:.2f}")
    print(f"Mean MDD: {mean_mdd:.2%}")

if __name__ == "__main__":
    analyze()
