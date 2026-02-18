import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import adfuller

def perform_adf_test(series):
    """
    Performs Augmented Dickey-Fuller test on a time series.
    Returns the p-value.
    """
    try:
        # constant, trend, or constant+trend?
        # Usually returns have 0 mean, so maybe 'nc' (no constant)? 
        # But let's stick to default 'c' (constant only) as robust default.
        result = adfuller(series.dropna(), autolag='AIC')
        return result[1] # p-value
    except:
        return 1.0 # Fail safe: assume non-stationary (high p-value)

from scipy import stats

def get_log_returns(prices_df):
    """
    Calculates log returns from a price DataFrame.
    Format: P_t / P_{t-1} -> ln(P_t) - ln(P_{t-1})
    """
    # Use numpy log on the ratio
    # Add small epsilon or handle zeros if necessary, but prices are usually > 0
    return np.log(prices_df / prices_df.shift(1)).dropna()

def estimate_multivariate_t_cov(returns_df):
    """
    Estimates the covariance matrix based on a fitted Multivariate t-distribution.
    Follows the user's specific scaling logic:
    1. Fit t-dist to get df (nu) and scatter matrix (Sigma_scale).
    2. Calc Daily Cov = (nu / (nu-2)) * Sigma_scale
    3. Calc Annual Cov (252) = Daily Cov * 252
    4. Calc Final 60-day Cov = Annual Cov * (60/252)
    
    If fitting fails or df <= 2 (infinite variance), falls back to Sample Covariance.
    """
    try:
        # returns_df should be log returns
        data = returns_df.values
        n_samples, n_features = data.shape
        
        # Current robust method:
        # Since strict Multivariate t-distribution fitting can be unstable or slow in high dimensions,
        # we can approximate or use a library if available. 
        # Standard scipy.stats.multivariate_t doesn't have a simple 'fit' method for unknown df in all versions.
        # Implementation Trick:
        # 1. Assume a common df for all assets (joint t-dist).
        # 2. Use an Expectation-Maximization (EM) algorithm or a simpler method of moments.
        #
        # For this specific task, a simple stable approach is often:
        # Fit univariate t to each margin to get an idea of tails, or use a fixed robust df (e.g. 4-8).
        # BUT the prompt implies "learning" from 252 days.
        # Let's try to estimate 'df' from the Mahalanobis distances of the data using Sample Covariance first.
        
        # 1. Centering
        mu = np.mean(data, axis=0)
        centered_data = data - mu
        
        # 2. Initial Covariance (Sample)
        S = np.cov(centered_data, rowvar=False) 
        inv_S = np.linalg.pinv(S)
        
        # 3. Estimate df (nu) iteratively or via Kurtosis
        # Kurtosis of t-dist = 6/(df-4)  (for df > 4) -> df = 4 + 6/kurtosis
        # Let's use average excess kurtosis
        avg_kurt = np.mean(stats.kurtosis(data, fisher=True)) # Excess kurtosis
        
        if avg_kurt > 0:
            est_df = 4.0 + 6.0 / avg_kurt
        else:
            est_df = 30.0 # Close to Normal
        
        # Clamp df to reasonable range for finance (e.g., 3 to 30)
        est_df = np.clip(est_df, 3.0, 100.0)
        
        # 4. Refine Covariance
        # For t-distribution, Covariance Matrix = (df / (df-2)) * Scale_Matrix
        # If we assume the Sample Covariance captures the "shape" but not the "scale" due to outliers:
        # Actually, Sample Covariance of t-distributed data IS an estimator of the true covariance,
        # but it can be noisy. 
        # The user specifically asked to "Fit t-dist... get optimal df... use that to predict variance".
        # 
        # Strict interpretation:
        # - The theoretical variance of variables following t(df, Scale) is (df/(df-2)) * Scale.
        # - If we simply use Sample Covariance, we ARE estimating the true variance.
        # - Maybe the user wants us to find the "Scale Matrix" first?
        # 
        # Let's implement a simple EM-step or adjustment:
        # Weights w_i = (df + p) / (df + Mahalanobis_dist_squared)
        # We will iterate a few times to get robust Scatter.
        
        nu = est_df
        p = n_features
        Theta = S # Initialize Scale Matrix with Sample Cov
        
        for _ in range(5):
            inv_Theta = np.linalg.pinv(Theta)
            delta_sq_vals = np.sum((centered_data @ inv_Theta) * centered_data, axis=1)
            weights = (nu + p) / (nu + delta_sq_vals)
            
            # Update Theta (Scale Matrix)
            # Theta_new = (1/N) * sum(w_i * x_i * x_i.T)
            # Create weighted covariance
            weighted_cov = np.dot(centered_data.T * weights, centered_data) / n_samples
            Theta = weighted_cov
            
        # Final Scale Matrix is Theta.
        # True Covariance of the fitted t-dist is (nu / (nu-2)) * Theta
        if nu > 2:
            daily_cov = (nu / (nu - 2)) * Theta
        else:
            daily_cov = Theta * 1.5 # Fallback multiplier if tails are super heavy
            
        # SCALING (User Requirement)
        # 252-day Covariance
        cov_252 = daily_cov * 252
        
        # 60-day Forecast Covariance
        cov_60 = cov_252 * (60 / 252)
        
        return cov_60
        
    except Exception as e:
        # Fallback to Sample Cov * 60 if t-dist fails
        # print(f"T-Dist estimation failed: {e}")
        return returns_df.cov() * 60
