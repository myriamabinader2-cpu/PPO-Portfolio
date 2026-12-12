# Attention-based PPO portfolio with turnover constraints

Code for "Attention-Based Deep Reinforcement Learning for Portfolio Optimization:
A Proximal Policy Optimization Framework with Turnover Constraints".

## Setup
pip install stable-baselines3==2.9.2 torch numpy pandas scipy matplotlib

Put the five price CSVs (AAPL, NVDA, SPY, GLD, BTC-USD) and DTB3.csv in the same folder as the script.
DTB3 is the FRED 3-month T-bill series, used as the risk-free rate.

## Run
Main results:
```
python ppo_portfolio_revised.py --data-dir . --rf-csv DTB3.csv --outdir out_main
```
Robustness: BTC-USD lagged one day:
```
python ppo_portfolio_revised.py --data-dir . --rf-csv DTB3.csv --btc-shift --outdir out_btcshift
```
Robustness: training up to 200,000 steps:
```
python ppo_portfolio_revised.py --data-dir . --rf-csv DTB3.csv --long --outdir out_long
```
Benchmarks only:
```
python ppo_portfolio_revised.py --data-dir . --rf-csv DTB3.csv --bench-only --outdir out_bench
```
Quick smoke test (about 2 minutes, synthetic data):
```
python ppo_portfolio_revised.py --synthetic --quick
```