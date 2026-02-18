# Risk Management Impact Analysis

## 1. Performance Comparison

| Metric | Pure Fundamental (Base) | Risk Managed (Vol Target + SMA) | Change |
| :--- | :--- | :--- | :--- |
| **Total Return** | 1586.33% | 769.05% | -817.28%p |
| **CAGR** | 30.27% | 22.43% | -7.84%p |
| **Annualized Volatility** | 25.03% | 16.18% | -8.85%p |
| **Sharpe Ratio** | 1.19 | 1.34 | 0.15 |
| **Max Drawdown (MDD)** | -31.98% | -19.94% | 12.04%p |

## 2. Analysis
- **Goal**: Reduce volatility and drawdown using Volatility Targeting (Target 18%) and Trend Following (SMA 200).
- **Result**: 
    - **MDD**: Improved from -31.98% to -19.94%.
    - **Volatility**: Reduced from 25.03% to 16.18%.
    - **Return Trade-off**: Total Return changed from 1586.33% to 769.05%.

## 3. Configuration
- **Risk Management**:
    - **Target Volatility**: 18%
    - **Trend Filter**: SPY > SMA(200) -> 100% exposure, else 50% exposure (Cash Ratio 50%)
    - **Cash Return**: 3.5%
