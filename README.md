# Heston Stochastic Volatility Calibration & Neural Network Surrogate

## Project Overview

This project builds an end-to-end quantitative finance pipeline for modeling and approximating the implied volatility surface of SPY options using the Heston stochastic volatility model and a neural network surrogate.

The pipeline begins with downloading and cleaning real SPY option chain data, computing Black-Scholes implied volatilities, constructing volatility smiles and surfaces, calibrating a Heston stochastic volatility model to market data, and finally training a neural network to approximate Heston-implied volatilities at extremely high speed.

The project combines:
- derivatives pricing
- stochastic volatility modeling
- numerical optimization
- Fourier methods
- implied volatility inversion
- machine learning surrogate modeling

---

# Objectives

The primary goals of the project are:

1. Construct real implied volatility surfaces from SPY option market data.
2. Implement the Heston stochastic volatility model from scratch.
3. Calibrate Heston parameters to observed market implied volatilities.
4. Analyze model fit quality across strikes and maturities.
5. Train a neural network surrogate to approximate Heston-implied volatility significantly faster than traditional numerical pricing methods.

---

# Project Pipeline

```text
SPY Options Data
        ↓
Data Cleaning & Filtering
        ↓
Black-Scholes Implied Volatility Extraction
        ↓
Volatility Smile & Surface Visualization
        ↓
Heston Characteristic Function
        ↓
Fourier-Based Heston Pricing
        ↓
Heston Calibration to Market IVs
        ↓
Synthetic Heston Dataset Generation
        ↓
Neural Network Surrogate Training
        ↓
Ultra-Fast IV Prediction
```

---

# Features

## Market Data Pipeline
- Downloads SPY option chains
- Cleans invalid or illiquid quotes
- Filters wide bid/ask spreads and unrealistic contracts
- Computes option moneyness and time-to-maturity

## Black-Scholes Utilities
- Black-Scholes pricing implementation
- Implied volatility inversion solver
- Smile and surface generation

## Heston Model Implementation
- Heston characteristic function
- Fourier inversion pricing framework
- Numerical integration for option valuation
- Support for calls and puts

## Calibration Engine
- Calibrates:
  - κ (mean reversion speed)
  - θ (long-run variance)
  - σ (volatility of volatility)
  - ρ (correlation)
  - v₀ (initial variance)
- Uses constrained optimization with L-BFGS-B
- Compares calibrated Heston IVs to market IVs

## Neural Network Surrogate
- Generates synthetic Heston training data
- Trains PyTorch neural network surrogate
- Approximates Heston-implied volatility directly
- Achieves millions of IV predictions per second

---

# Results

## Heston Calibration
- Successfully reproduces realistic SPY volatility smile structure
- Captures equity skew behavior through negative correlation parameter
- Produces calibrated volatility surfaces across expirations

### Example Calibration Metrics
- Heston calibration RMSE: ~3 vol points
- Stable calibrated stochastic volatility parameters

---

## Neural Network Surrogate Performance

### Final Surrogate Metrics
- RMSE: ~1.18 volatility points
- MAE: ~0.41 volatility points
- Prediction Speed: ~5.4 million IV predictions/sec

### Key Insight
The neural network surrogate dramatically accelerates Heston-implied volatility estimation compared to traditional Fourier-based pricing while maintaining strong approximation accuracy.

---

## Market vs Heston Smile

![Market vs Heston Smile](reports/figures/market_vs_heston_smile.png)

---

## Neural Network Predicted vs True IV

![NN Predicted vs True](reports/figures/surrogate_predicted_vs_true.png)

---

## Surrogate Training Loss

![Training Loss](reports/figures/surrogate_training_loss.png)

---

# Technologies Used

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- PyTorch
- scikit-learn
- tqdm

---

# Example Outputs

The project generates:
- implied volatility smiles
- implied volatility surfaces
- Heston vs market fit comparisons
- surrogate model training diagnostics
- predicted vs true IV plots
- calibration result reports

---

# Future Improvements

Potential extensions include:
- local volatility calibration
- jump-diffusion extensions
- rough volatility models
- GPU acceleration
- transformer-based volatility surface models
- surrogate-assisted real-time calibration
- American option support
- volatility forecasting applications

---

# Author

Parker Boyce