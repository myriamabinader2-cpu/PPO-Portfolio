# Attention-based PPO portfolio with turnover constraints

Code for "Turnover Control Matters, Attention Does Not: Evidence from a Proximal Policy Optimization Framework"

## Setup
pip install stable-baselines3==2.9.2 torch numpy pandas scipy matplotlib

The five price CSVs and DTB3.csv are already included. Keep them in the same folder as the script.
DTB3 is the FRED 3-month T-bill series, used as the risk-free rate.

## Data
Daily price histories (Jan 2020 to Dec 2025) for AAPL, NVDA, SPY, GLD and BTC-USD were downloaded from Investing.com
(BTC-USD: Bitfinex history). They are included here for replication only; the original data belong to their provider.
Risk-free rate: FRED series DTB3 (3-month Treasury bill).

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
Data-snooping (SPA) test:
```
python spa_test.py out_main/test_series.npz results_revised/bench_only_series.npz
```
