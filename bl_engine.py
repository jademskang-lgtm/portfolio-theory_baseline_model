import pandas as pd
import numpy as np
from pypfopt import black_litterman
from pypfopt import risk_models

# --- Black-Litterman Engine ---

def get_market_prior(prices, risk_free_rate=0.035, risk_model="Sample Covariance"):
    """
    Calculates Market Prior (Equilibrium Return and Covariance).
    """
    # 1. Covariance (S)
    # Using existing logic or PyPortfolioOpt
    if risk_model == "Ledoit-Wolf":
        S = risk_models.CovarianceShrinkage(prices).ledoit_wolf()
    else:
        S = risk_models.sample_cov(prices)
        
    # 2. Market Caps (Optional, for now Equi-weight or use simple assumption)
    # BL requires market weights to get Implied Equilibrium Returns (Pi).
    # If we don't have market caps, we can assume Equal Weights (1/N) as "Market"
    # or use a proxy. 
    # Let's use Equal Weights as the "Market Portfolio" if no caps provided.
    
    n_assets = len(prices.columns)
    market_weights = pd.Series(1/n_assets, index=prices.columns)
    
    # 3. Delta (Risk Aversion)
    # Standard: 2.5 or calculate from market return.
    # We construct an equal-weighted market index from the prices
    market_prices_index = prices.mean(axis=1)
    
    delta = black_litterman.market_implied_risk_aversion(market_prices_index, frequency=252, risk_free_rate=risk_free_rate)
    # Note: market_prices=None means it calculates market return from the prices provided (Equal Weighted Index)
    
    # 4. Implied Equilibrium Returns (Pi)
    # Pi = Delta * S * w_mkt
    prior_mu = black_litterman.market_implied_prior_returns(market_caps=market_weights, risk_aversion=delta, cov_matrix=S, risk_free_rate=risk_free_rate)
    
    return prior_mu, S, delta

def scores_to_views(predictions, prices, conf_scale=1.0):
    """
    Converts ML Ranking Scores to BL Views (P, Q) & Omega.
    
    predictions: DataFrame [ticker, pred_score] for a SINGLE DATE.
    prices: DataFrame of recent history (for volatility calculation).
    conf_scale: Multiplier for Confidence (Omega). Higher = Stronger View (Lower Omega).
    """
    # Filter only assets in prices columns
    valid_preds = predictions[predictions['ticker'].isin(prices.columns)].copy()
    if valid_preds.empty:
        return None, None, None
    
    # Sort by Score
    valid_preds.sort_values('pred_score', ascending=False, inplace=True)
    tickers = valid_preds['ticker'].tolist()
    scores = valid_preds['pred_score'].tolist()
    
    n = len(tickers)
    k = max(1, int(n * 0.2)) # Top/Bottom 20%
    
    top_tickers = tickers[:k]
    bot_tickers = tickers[-k:]
    
    # Calculate Average Score Difference
    top_score = np.mean(scores[:k])
    bot_score = np.mean(scores[-k:])
    score_diff = top_score - bot_score
    
    if score_diff <= 0:
        return None, None, None # No clear signal
        
    # --- Construct View (Q) ---
    # We View that Top will outperform Bottom by X%.
    # HACK: Map Score Diff to Annualized Excess Return.
    # Sigmoid to bound it? 
    # Let's assume max reasonable outperformance is 20% annualized?
    # Simple linear mapping: Q = Score_Diff * 0.05 (Sensitivity)
    # Or just fixed 5% view if score diff is positive?
    # Let's use a Sigmoid-like scaling.
    # Q = 0.20 * tanh(score_diff)
    
    view_magnitude = 0.20 * np.tanh(score_diff) # Max 20% annualized
    Q = np.array([view_magnitude])
    
    # --- Construct Link Matrix (P) ---
    # Top +1/K, Bottom -1/K
    assets = prices.columns.tolist()
    P = np.zeros((1, len(assets)))
    
    for t in top_tickers:
        idx = assets.index(t)
        P[0, idx] = 1.0 / k
        
    for t in bot_tickers:
        idx = assets.index(t)
        P[0, idx] = -1.0 / k
        
    # --- Construct Omega (Confidence) ---
    # Standard: proportional to Variance of View
    # Omega = tau * P * S * P.T
    # We adjust by confidence:
    # If model is confident (large score_diff), we divide Omega by Factor.
    # Factor = 1 + score_diff
    
    # Calculate Volatility of the View Portfolio
    # vol_view = sqrt(P S P.T)
    # We need S (Covariance)
    S = risk_models.sample_cov(prices)
    view_var = np.dot(np.dot(P, S), P.T).item()
    
    tau = 0.05 # Standard BL parameter
    omega_scalar = tau * view_var
    
    # Adjust for confidence (Higher Diff -> Lower Omega)
    confidence_multiplier = conf_scale * (1.0 + score_diff)
    omega_final = np.array([[omega_scalar / confidence_multiplier]])
    
    return P, Q, omega_final

def get_bl_posterior(prices, predictions, risk_free_rate=0.035):
    """
    Main function to get Posterior Mean and Covariance.
    """
    # 1. Prior
    prior_mu, S, delta = get_market_prior(prices, risk_free_rate)
    
    # 2. Views
    P, Q, Omega = scores_to_views(predictions, prices)
    
    if P is None:
        # No views, return Prior
        return prior_mu, S
        
    # 3. Posterior
    bl = black_litterman.BlackLittermanModel(
        S, 
        pi=prior_mu, 
        absolute_views=None, # P/Q used instead
        Q=Q, 
        P=P, 
        omega=Omega, 
        tau=0.05
    )
    
    post_ret = bl.bl_returns()
    post_cov = bl.bl_cov()
    
    return post_ret, post_cov

if __name__ == "__main__":
    pass
