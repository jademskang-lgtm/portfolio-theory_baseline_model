# Portfolio Robustness Test Report (Macro Model)

## 1. Performance Summary
| Metric | Value |
| :--- | :--- |
| **Total Return** | 249.95% |
| **CAGR** | 12.44% |
| **Annualized Volatility** | 20.81% |
| **Sharpe Ratio** | 0.91 |
| **Max Drawdown (MDD)** | -40.03% |

## 2. Key Features
Based on the ML model's feature importance analysis, the top driving factors were:
**vol_60, z_sector_mom_252, rank_vol_60, z_sector_vol_60, z_uni_mom_252**

## 3. Configuration
- **Universe**: Top 100 NASDAQ + Top 100 KOSPI (Dynamic Universe)
- **Strategy**: ML-Enhanced Black-Litterman Allocation with Macro Features
- **Period**: 2015-06-01 to 2026-02-03
