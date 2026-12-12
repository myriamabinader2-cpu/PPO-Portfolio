
#!/usr/bin/env python3
"""
ppo_portfolio_revised.py
══════════════════════════════════════════════════════════════════════════════
RUN
    python ppo_portfolio_revised.py --data-dir <folder with the 5 CSVs> \
                                    --rf-csv DTB3.csv
    python ppo_portfolio_revised.py --synthetic --quick      # 2-minute smoke test
Flags:  --long (add 100k/200k checkpoints)   --btc-shift (BTC one-day lag)
        --no-wf-nested   --final-seeds N   --wf-seeds N   --outdir DIR
Risk-free: download FRED series DTB3 (3-month T-bill, daily, % p.a.) as CSV
(columns DATE,DTB3) and pass it with --rf-csv.  Without it, --rf-const is used
(annual, default 0.0 => the old zero-rf convention; a warning is printed).

WHAT CHANGED  (search the tag in the code)
  [FIX-EVAL]  The old evaluation env started at t = HIST (146), so the DRL
              models were scored on only ~80 of the 227 test days while the
              benchmarks were scored on all 227 and then truncated to the
              wrong days for the JK test.  The env now receives a HIST-day
              warm-up prefix so DRL and benchmarks cover exactly the same days.
  [FIX-NET]   old metrics(): net Sharpe = gross Sharpe - cost*turnover*sqrt(252)
              (not a Sharpe of net returns).  Now: net_r = gross_r - tc*turnover
              day by day; Sharpe of (net_r - rf).  (C30)
  [FIX-JK]    old jk_test() multiplied z by sqrt(252) although theta already
              contains 1/T and Sharpe was daily => z inflated ~15.9x.  Replaced
              by the Memmel-corrected JK test, plus the Ledoit-Wolf (2008)
              studentised circular block bootstrap (HAC), run on the
              SEED-AVERAGED net return series, plus seed-level paired tests and
              a Deflated Sharpe Ratio.  (C22, C34)
  [FIX-LAG]   LagrangianCB used only the LAST step's turnover (the infos of the
              last env step) and eta=1e-3 left lambda ~0.  It now averages the
              whole rollout, eta is larger, and lambda is logged.  (C18)
  [FIX-ABL]   8-cell factorial ablation: attention x band x Lagrangian, same
              reward / observation / action space everywhere.  (C37)
  [FIX-BM]    benchmark engine with documented spec (252-day lookback, monthly
              rebalance, bounds 5-40 %, Ledoit-Wolf covariance): EW daily /
              monthly / 5 % band, min-variance, risk parity, MV sample, MV
              shrinkage, MV static (original), SPY.  All net of the same cost.
              (C23, C33)
  [FIX-CKPT]  checkpoints 1k..50k (100k/200k with --long), untrained-policy
              baseline, early stopping on validation.  (C20)
  [FIX-WF]    walk-forward: window-specific scaling, nested hyper-parameter
              selection inside each training window (no overlap with later
              test windows), 10 seeds, same cost on benchmarks.  (C13, C23)
  [FIX-T1]    Table 1 computed from the data (simple + log returns, raw and
              excess kurtosis, rf-adjusted Sharpe, split/outlier check).  (C26)
  [FIX-MDD]   weight-path figure + EW-trough diagnostic + stability metrics.
              (C31)
  [FIX-REPRO] run manifest (versions, data hashes, config, seeds), tables as
              CSV, figures named after the paper's figure numbers.  (C28, C44)
══════════════════════════════════════════════════════════════════════════════
"""
import argparse, os, sys, json, time, random, hashlib, platform, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from scipy.stats import norm as sp_norm, skew, kurtosis, ttest_rel, wilcoxon
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(1)
BASE = os.path.dirname(os.path.abspath(__file__))

# ═══════════════════════════════════════════════════════════════════════════ #
#  CLI + configuration                                                        #
# ═══════════════════════════════════════════════════════════════════════════ #
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=BASE)
ap.add_argument("--rf-csv", default=None)
ap.add_argument("--rf-const", type=float, default=0.0)
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--long", action="store_true")
ap.add_argument("--btc-shift", action="store_true")
ap.add_argument("--bench-only", action="store_true", help="recompute only the benchmark rows (test period + walk-forward windows) and exit")
ap.add_argument("--no-wf-nested", action="store_true")
ap.add_argument("--final-seeds", type=int, default=None)
ap.add_argument("--wf-seeds", type=int, default=None)
ap.add_argument("--outdir", default="results_revised")
args = ap.parse_args()

OUT = args.outdir
for sub in ("figures", "tables"):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)

FILE_MAP = {
    "AAPL":    "Apple Stock Price History (3).csv",
    "NVDA":    "NVIDIA Stock Price History (2).csv",
    "SPY":     "SPY ETF Stock Price History (3).csv",
    "GLD":     "GLD ETF Stock Price History (2).csv",
    "BTC-USD": "BTC_USD Bitfinex Historical Data (1).csv",
}
TICKERS = ["AAPL", "NVDA", "SPY", "GLD", "BTC-USD"]
N = len(TICKERS)
SPY_IDX = TICKERS.index("SPY")
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
OBS_WINDOW, MOM_WINDOWS = 20, [21, 63, 126]
HIST = OBS_WINDOW + max(MOM_WINDOWS)                    # 146
W_LB, W_UB = 0.05, 0.40
TC_TRAIN, TC_EVAL = 1e-4, 1e-3
LR, N_STEPS, BATCH_SIZE = 3e-4, 512, 64
GAMMA, GAE_LAM, ENT_COEF, CLIP_RANGE = 0.99, 0.95, 1e-4, 0.2
REWARD_WIN = 60
D_MODEL = 32
TOKEN_DIM = 20 + 2 + len(MOM_WINDOWS) + 1 + 1           # 27
DELTA_MAX = 0.1
ETA_LAM = 2.0            # [FIX-LAG] dual step; lambda trace is saved so you can check it binds
OBS_DIM_BASE = OBS_WINDOW * N + OBS_WINDOW + N + N * len(MOM_WINDOWS)
OBS_DIM_ATTN = N * TOKEN_DIM + 4
WF_TRAIN_DAYS, WF_TEST_DAYS, WF_STEP_DAYS = 500, 250, 250
LOOKBACK, MONTH = 252, 21

if args.quick:
    CFG = dict(ORIG_ALPHAS=[0.1], ORIG_BETAS=[0.01], ATTN_ALPHAS=[0.0], ATTN_TMAXS=[0.05],
               GRID_SEEDS=1, GRID_STEPS=1024, CKPTS=[512, 1024], CONV_SEEDS=1,
               FINAL_SEEDS=2, WF_SEEDS=1, WF_CANDS=[512, 1024], WF_ALPHAS=[0.1],
               WF_ATTN_ALPHAS=[0.0], BOOT_B=100, BOOT_BLOCK=21)
else:
    CFG = dict(ORIG_ALPHAS=[0.1, 0.5, 1.0], ORIG_BETAS=[0.01, 0.1],
               ATTN_ALPHAS=[0.0, 20.0], ATTN_TMAXS=[0.02, 0.05],
               GRID_SEEDS=2, GRID_STEPS=10_000,
               CKPTS=[1000, 2000, 5000, 10_000, 20_000, 50_000]
                     + ([100_000, 200_000] if args.long else []),
               CONV_SEEDS=3, FINAL_SEEDS=10, WF_SEEDS=10,
               WF_CANDS=[5000, 10_000, 20_000], WF_ALPHAS=[0.1, 1.0],
               WF_ATTN_ALPHAS=[0.0, 20.0], BOOT_B=3000, BOOT_BLOCK=21)
if args.final_seeds: CFG["FINAL_SEEDS"] = args.final_seeds
if args.wf_seeds:    CFG["WF_SEEDS"] = args.wf_seeds
WF_NESTED = not (args.no_wf_nested or args.quick)
T0_ALL = time.time()

def log(*a): print(*a, flush=True)
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

# ═══════════════════════════════════════════════════════════════════════════ #
#  Data                                                                       #
# ═══════════════════════════════════════════════════════════════════════════ #
def load_csv(path):
    df = pd.read_csv(path, thousands=",")
    df.columns = [c.strip().strip('"') for c in df.columns]
    close_col = next((c for c in df.columns if c.lower() in ("price", "close")), None)
    if close_col is None:
        raise ValueError(f"No Price/Close column in {path}: {list(df.columns)}")
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y", errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    return pd.to_numeric(df[close_col].astype(str).str.replace(",", ""),
                         errors="coerce").dropna()

def synthetic_prices(T=1509, seed=7):
    rng = np.random.default_rng(seed)
    mu = np.array([.20, .45, .13, .12, .40]) / 252
    vol = np.array([.28, .55, .19, .13, .70]) / np.sqrt(252)
    C = np.array([[1, .6, .7, .0, .3], [.6, 1, .6, .0, .3], [.7, .6, 1, .0, .3],
                  [.0, .0, .0, 1, .1], [.3, .3, .3, .1, 1]])
    L = np.linalg.cholesky(C)
    r = mu + (rng.standard_normal((T, N)) @ L.T) * vol
    idx = pd.bdate_range("2020-01-02", periods=T)
    return pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=idx, columns=TICKERS)

if args.synthetic:
    px_all = synthetic_prices(); data_files = {}
else:
    frames, data_files = {}, {}
    for tk, fn in FILE_MAP.items():
        p = os.path.join(args.data_dir, fn)
        frames[tk] = load_csv(p)
        data_files[tk] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        log(f"  {tk}: {len(frames[tk])} rows ({frames[tk].index[0].date()} → {frames[tk].index[-1].date()})")
    px_all = pd.DataFrame(frames).dropna()
    px_all = px_all[px_all.index >= "2020-01-01"]
if args.btc_shift:          # [C13-ii] BTC priced one day earlier than the equity close
    px_all["BTC-USD"] = px_all["BTC-USD"].shift(1)
    px_all = px_all.dropna()
log(f"Merged: {len(px_all)} common days ({px_all.index[0].date()} → {px_all.index[-1].date()})")

R_raw = px_all.pct_change().dropna().values.astype(np.float32)   # simple returns
DATES = px_all.index[1:]
n_ret = len(R_raw)

# [FIX-RF] daily risk-free series aligned with return dates ------------------
def find_rf_csv(explicit):
    """Use --rf-csv if given; otherwise auto-detect DTB3*.csv next to the script / in --data-dir / cwd."""
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(f"--rf-csv file not found: {explicit}")
        return explicit
    import glob
    for folder in (args.data_dir, BASE, os.getcwd()):
        hits = sorted(glob.glob(os.path.join(folder, "DTB3*.csv")) + glob.glob(os.path.join(folder, "dtb3*.csv")))
        if hits: return hits[0]
    return None

def load_rf(path, dates, const_annual):
    if path:
        d = pd.read_csv(path)
        d.columns = [str(c).strip() for c in d.columns]
        dcol = d.columns[0]
        vcol = next((c for c in d.columns if c.upper() == "DTB3"), d.columns[1])
        d[dcol] = pd.to_datetime(d[dcol], errors="coerce")
        d[vcol] = pd.to_numeric(d[vcol], errors="coerce")        # FRED writes '.' on holidays → NaN
        s = d.dropna(subset=[dcol]).set_index(dcol)[vcol].sort_index()
        s = s[~s.index.duplicated(keep="last")].dropna()
        if s.empty:
            raise ValueError(f"{path}: no numeric rate values found (columns: {list(d.columns)})")
        s = s.reindex(s.index.union(dates)).ffill().reindex(dates).bfill()
        rf = (s.values / 100.0 / 252.0).astype(np.float64)
        log(f"Risk-free: {path}  | rows {len(d)} | mean {s.mean():.2f}% p.a. over the sample "
            f"(min {s.min():.2f}%, max {s.max():.2f}%)")
        return rf, f"FRED DTB3 from {path}"
    log("=" * 70 + f"\nWARNING: no DTB3 file found/passed → using constant rf = {const_annual:.2%} p.a.\n"
        "Put DTB3.csv in the script folder or run with --rf-csv DTB3.csv\n" + "=" * 70)
    return np.full(len(dates), const_annual / 252.0), f"constant {const_annual:.2%}"

RF, RF_SRC = load_rf(find_rf_csv(args.rf_csv), DATES, args.rf_const)
assert not np.isnan(RF).any(), "NaN in risk-free series"

# split on the RETURN array (no day is lost between segments)
n_train = int((n_ret + 1) * TRAIN_FRAC); n_val = int((n_ret + 1) * VAL_FRAC)
I_TR, I_VAL = n_train - 1, n_train + n_val - 1                     # segment ends
SEG = dict(train=(0, I_TR), val=(I_TR, I_VAL), test=(I_VAL, n_ret))
for k, (a, b) in SEG.items():
    log(f"  {k:5s}: {b - a:4d} days  {DATES[a].date()} → {DATES[b - 1].date()}")
MU_SC = R_raw[:I_TR].mean(0); SD_SC = np.where(R_raw[:I_TR].std(0) == 0, 1, R_raw[:I_TR].std(0))

def ctx(a, b, mu=MU_SC, sd=SD_SC):
    """[FIX-EVAL] arrays for evaluating days a..b-1 with a HIST-day warm-up prefix."""
    raw = R_raw[a - HIST:b]
    return ((raw - mu) / sd).astype(np.float32), raw

def train_arrays(a, b, mu=MU_SC, sd=SD_SC):
    raw = R_raw[a:b]
    return ((raw - mu) / sd).astype(np.float32), raw

# ═══════════════════════════════════════════════════════════════════════════ #
#  Table 1 — descriptive statistics straight from the data  [FIX-T1]          #
# ═══════════════════════════════════════════════════════════════════════════ #
def table1():
    rows = []
    rets = pd.DataFrame(R_raw, columns=TICKERS)
    for i, tk in enumerate(TICKERS):
        r = rets[tk].values.astype(np.float64); lr = np.log1p(r)
        ex = r - RF
        rows.append(dict(
            asset=tk, n_days=len(r),
            first_price=float(px_all[tk].iloc[0]), last_price=float(px_all[tk].iloc[-1]),
            ann_ret_geo=float(np.prod(1 + r) ** (252 / len(r)) - 1),
            ann_ret_arith=float(r.mean() * 252),
            ann_vol_log=float(lr.std(ddof=1) * np.sqrt(252)),
            sharpe_rf0=float(r.mean() / r.std(ddof=1) * np.sqrt(252)),
            sharpe_excess=float(ex.mean() / ex.std(ddof=1) * np.sqrt(252)),
            skew=float(skew(lr)), kurtosis_raw=float(kurtosis(lr, fisher=False)),
            kurtosis_excess=float(kurtosis(lr, fisher=True)),
            max_abs_daily_move=float(np.abs(r).max()),
            n_moves_gt_30pct=int((np.abs(r) > 0.30).sum())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "tables", "table1_descriptive.csv"), index=False)
    log("\nTABLE 1 (recomputed):\n" + df.round(3).to_string(index=False))
    log("  → check NVDA/AAPL first_price & max_abs_daily_move: un-adjusted stock splits "
        "(NVDA 4:1 Jul-2021, 10:1 Jun-2024) show up as |move| > 30 %.")
    return df
T1 = table1()

# ═══════════════════════════════════════════════════════════════════════════ #
#  Environments                                                               #
# ═══════════════════════════════════════════════════════════════════════════ #
def _shrink_cov(R, shrink=0.1):
    if R.shape[0] < 3: return np.eye(N)
    S = np.cov(R.T)
    return (1 - shrink) * S + shrink * (np.trace(S) / N) * np.eye(N)

def _proj_np(w):
    for _ in range(500):
        w = np.clip(w, W_LB, W_UB); s = w.sum()
        if abs(s - 1) < 1e-9: break
        w = w / s
    return w.astype(np.float32)

class BasePortfolioEnv(gym.Env):
    """Original base PPO env (flat state, Sharpe − α|MDD| − β·HHI reward)."""
    def __init__(self, ret_sc, ret_raw, alpha=0.5, beta=0.1, tc=TC_TRAIN):
        super().__init__()
        self.ret_sc, self.ret_raw = ret_sc, ret_raw
        self.alpha, self.beta, self.tc = alpha, beta, tc
        self.T = ret_sc.shape[0]
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM_BASE,), np.float32)
        self.action_space = spaces.Box(-3., 3., (N,), np.float32)
        self.reset()

    @staticmethod
    def _proj(logits):
        w = np.exp(logits - logits.max()); w /= w.sum()
        return _proj_np(w)

    def _obs(self):
        t = self.t; w0 = max(0, t - OBS_WINDOW)
        r20 = self.ret_sc[w0:t]
        if r20.shape[0] < OBS_WINDOW:
            r20 = np.vstack([np.zeros((OBS_WINDOW - r20.shape[0], N), np.float32), r20])
        vols = [float(self.ret_raw[max(0, t - OBS_WINDOW + d - OBS_WINDOW):
                                   max(0, t - OBS_WINDOW + d)].std())
                if max(0, t - OBS_WINDOW + d) > max(0, t - OBS_WINDOW + d - OBS_WINDOW) else 0.
                for d in range(OBS_WINDOW)]
        moms = []
        for k in MOM_WINDOWS:
            s_ = max(0, t - k)
            for i in range(N):
                moms.append(np.clip(float(np.prod(1 + self.ret_raw[s_:t, i]) - 1), -2, 2))
        return np.concatenate([r20.flatten(), np.array(vols, np.float32),
                               self.w_prev, np.array(moms, np.float32)])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = HIST; self.w_prev = np.full(N, 1 / N, np.float32); self._hist = []
        return self._obs(), {}

    def step(self, action):
        if self.t >= self.T:
            return self._obs(), 0., True, False, {}
        w_t = self._proj(action); r_t = self.ret_raw[self.t]
        tv = float(np.abs(w_t - self.w_prev).sum())
        r_net = float(w_t @ r_t) - self.tc * tv
        self._hist.append(r_net)
        win = np.array(self._hist[-REWARD_WIN:], np.float64)
        sh = win.mean() / (win.std() + 1e-9) * np.sqrt(252) if len(win) > 1 else 0.
        cum = np.cumprod(1 + win); mdd = float(np.min(cum / np.maximum.accumulate(cum)) - 1)
        reward = sh - self.alpha * abs(mdd) - self.beta * float(np.sum(w_t ** 2))
        self.w_prev = (w_t * (1 + r_t) / max(1e-6, 1 + float(w_t @ r_t))).astype(np.float32)
        self.t += 1
        return self._obs(), float(reward), self.t >= self.T, False, \
            {"tv": tv, "r_net": r_net, "w": w_t.copy()}

def _asset_tokens(ret_sc, ret_raw, t, w_prev):
    w0 = max(0, t - OBS_WINDOW); r20 = ret_sc[w0:t]
    if r20.shape[0] < OBS_WINDOW:
        r20 = np.vstack([np.zeros((OBS_WINDOW - r20.shape[0], N), np.float32), r20])
    r60 = ret_raw[max(0, t - 60):t] if t > 0 else np.zeros((1, N))
    r_now = ret_raw[t - 1] if t > 0 else np.zeros(N)
    w_dr = w_prev * (1 + r_now) / max(1e-6, 1 + float(w_prev @ r_now))
    cov60 = _shrink_cov(r60)
    pv = max(1e-10, float(w_dr @ cov60 @ w_dr)); mrc = (cov60 @ w_dr) / np.sqrt(pv)
    toks = []
    for i in range(N):
        v20 = float(np.std(ret_raw[w0:t, i])) if t - w0 > 1 else 0.
        v60 = float(np.std(r60[:, i])) if r60.shape[0] > 1 else 0.
        moms = [np.clip(float(np.prod(1 + ret_raw[max(0, t - k):t, i]) - 1), -2, 2) for k in MOM_WINDOWS]
        toks.append(np.concatenate([r20[:, i].astype(np.float32), [v20, v60], moms,
                                    [w_dr[i]], [mrc[i]]], dtype=np.float32))
    return np.stack(toks)

class AttentionPortfolioEnv(gym.Env):
    """
    Unified environment for the 2×2×2 ablation.  Observation, action space and
    reward are IDENTICAL in all 8 cells; only `use_band` (no-trade band on/off)
    and the Lagrange multiplier `lamda` (driven by LagrangianCB; stays 0 when
    the callback is not attached) differ.
        reward_t = D_t − α·ΔDD_t − β·HHI_t − λ·max(0, TO_t − T_max)        (Eq. 8a)
    """
    def __init__(self, ret_sc, ret_raw, alpha=20., beta=0., tc=TC_TRAIN,
                 lamda=0., t_max=0.05, use_band=True):
        super().__init__()
        self.ret_sc, self.ret_raw = ret_sc, ret_raw
        self.alpha, self.beta, self.tc = alpha, beta, tc
        self.lamda, self.t_max, self.use_band = lamda, t_max, use_band
        self.T = ret_sc.shape[0]; self.eta_A = 1 / 60
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM_ATTN,), np.float32)
        self.action_space = spaces.Box(-3., 3., (2 * N,), np.float32)
        self.reset()

    @staticmethod
    def _proj(logits):
        return _proj_np(torch.softmax(torch.tensor(logits, dtype=torch.float32), 0).numpy())

    def _ntb(self, w_tgt, delta):
        b_lo = np.clip(w_tgt - delta, W_LB, W_UB); b_hi = np.clip(w_tgt + delta, W_LB, W_UB)
        w = np.clip(self.w_drift, b_lo, b_hi); s = w.sum()
        return (w / s).astype(np.float32) if s > 0 else w

    def _obs(self):
        tok = _asset_tokens(self.ret_sc, self.ret_raw, self.t, self.w_prev)
        c = np.array([self.A_t, self.B_t, self.DD_t, float(np.sum(self.w_prev ** 2))], np.float32)
        return np.concatenate([tok.flatten(), c])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = HIST; self.w_prev = np.full(N, 1 / N, np.float32); self.w_drift = self.w_prev.copy()
        self.port_val = 1.; self.peak = 1.; self.A_t = 0.; self.B_t = 0.; self.DD_t = 0.
        return self._obs(), {}

    def step(self, action):
        if self.t >= self.T:
            return self._obs(), 0., True, False, {}
        w_tgt = self._proj(action[:N])
        if self.use_band:
            delta = DELTA_MAX * torch.sigmoid(torch.tensor(action[N:])).numpy()
            w_t = self._ntb(w_tgt, delta)
        else:
            w_t = w_tgt
        r_t = self.ret_raw[self.t]
        tv = float(np.abs(w_t - self.w_drift).sum())
        r_net = float(w_t @ r_t) - self.tc * tv
        self.port_val *= (1 + r_net); self.peak = max(self.peak, self.port_val)
        dd_new = 1. - self.port_val / self.peak
        dA = r_net - self.A_t; dB = r_net ** 2 - self.B_t
        den = max((self.B_t - self.A_t ** 2) ** 1.5, 1e-8)
        D_t = (self.B_t * dA - 0.5 * self.A_t * dB) / den
        self.A_t += self.eta_A * dA; self.B_t += self.eta_A * dB
        dd_inc = max(0., dd_new - self.DD_t); self.DD_t = dd_new
        reward = (D_t - self.alpha * dd_inc - self.beta * float(np.sum(w_t ** 2))
                  - self.lamda * max(0., tv - self.t_max))
        self.w_drift = (w_t * (1 + r_t) / max(1e-6, 1 + float(w_t @ r_t))).astype(np.float32)
        self.w_prev = w_t; self.t += 1
        return self._obs(), float(reward), self.t >= self.T, False, \
            {"tv": tv, "r_net": r_net, "w": w_t.copy()}

class CrossAssetAttn(BaseFeaturesExtractor):
    def __init__(self, obs_space, d=D_MODEL):
        super().__init__(obs_space, features_dim=d + 4)
        self.d = d
        self.enc = nn.Sequential(nn.Linear(TOKEN_DIM, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.u_embed = nn.Parameter(torch.randn(N, d) * 0.02)
        self.W_Q, self.W_K = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.W_V, self.W_O = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.W_c = nn.Linear(5, d, bias=False); self.ln = nn.LayerNorm(d)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, obs):
        B = obs.shape[0]
        tokens = obs[:, :N * TOKEN_DIM].view(B, N, TOKEN_DIM); c = obs[:, N * TOKEN_DIM:]
        h = self.enc(tokens) + self.u_embed
        w_prev = tokens[:, :, TOKEN_DIM - 2:TOKEN_DIM - 1]
        hold = torch.cat([w_prev, c.unsqueeze(1).expand(-1, N, -1)], -1)
        Q = self.W_Q(h) + self.W_c(hold); K = self.W_K(h); V = self.W_V(h)
        A = torch.softmax(torch.bmm(Q, K.transpose(1, 2)) * (self.d ** -0.5), -1)
        z = self.ln(h + self.W_O(torch.bmm(A, V)))
        return torch.cat([z.mean(1), c], -1)

class AttentionPolicy(ActorCriticPolicy):
    def __init__(self, *a, d=D_MODEL, **kw):
        kw.setdefault("net_arch", dict(pi=[64], vf=[64]))
        super().__init__(*a, **kw, features_extractor_class=CrossAssetAttn,
                         features_extractor_kwargs=dict(d=d))

class LagrangianCB(BaseCallback):
    """[FIX-LAG] dual ascent on the MEAN turnover of the whole rollout."""
    def __init__(self, envs, t_max, eta=ETA_LAM):
        super().__init__(); self.envs, self.t_max, self.eta = envs, t_max, eta
        self.lam = 0.; self._tv = []; self.trace = []
    def _on_step(self):
        for info in (self.locals.get("infos") or []):
            if "tv" in info: self._tv.append(info["tv"])
        return True
    def _on_rollout_end(self):
        if self._tv:
            tbar = float(np.mean(self._tv))
            self.lam = max(0., self.lam + self.eta * (tbar - self.t_max))
            self.trace.append(dict(step=int(self.num_timesteps), mean_turnover=tbar, lam=self.lam))
            self._tv = []
            for e in self.envs: e.lamda = self.lam
        return True

# ═══════════════════════════════════════════════════════════════════════════ #
#  Model registry (orig base + 8 factorial cells + extras)                    #
# ═══════════════════════════════════════════════════════════════════════════ #
def cell(attn, band, lag, d=D_MODEL):
    return dict(kind="unified", attn=attn, band=band, lag=lag, d=d)
def cname(s):
    if s["kind"] == "orig": return "orig_base"
    return f"{'attn' if s['attn'] else 'mlp'}|band{int(s['band'])}|lag{int(s['lag'])}" + \
           (f"|d{s['d']}" if s["d"] != D_MODEL else "")
SPECS = {"orig_base": dict(kind="orig")}
for a_ in (1, 0):
    for b_ in (1, 0):
        for l_ in (1, 0):
            SPECS[cname(cell(a_, b_, l_))] = cell(a_, b_, l_)
SPECS["attn|band1|lag1|d16"] = cell(1, 1, 1, d=16)
PROPOSED = "attn|band1|lag1"
FACTORIAL = [k for k in SPECS if k not in ("orig_base", "attn|band1|lag1|d16")]

def build(spec, sc, raw, seed, hp):
    set_seed(seed)
    cb = None
    if spec["kind"] == "orig":
        env = BasePortfolioEnv(sc, raw, alpha=hp["alpha_o"], beta=hp["beta_o"])
        pol, pk = "MlpPolicy", {}
    else:
        env = AttentionPortfolioEnv(sc, raw, alpha=hp["alpha_dd"], beta=0.,
                                    t_max=hp["tmax"], use_band=bool(spec["band"]))
        if spec["lag"]: cb = LagrangianCB([env], t_max=hp["tmax"])
        pol, pk = (AttentionPolicy, dict(d=spec["d"])) if spec["attn"] else ("MlpPolicy", {})
    vec = DummyVecEnv([lambda e=env: e])
    m = PPO(pol, vec, learning_rate=LR, n_steps=N_STEPS, batch_size=BATCH_SIZE, gamma=GAMMA,
            gae_lambda=GAE_LAM, ent_coef=ENT_COEF, clip_range=CLIP_RANGE, verbose=0,
            seed=seed, device="cpu", policy_kwargs=pk)
    return m, cb

def fit(spec, sc, raw, steps, seed, hp):
    m, cb = build(spec, sc, raw, seed, hp)
    if steps > 0: m.learn(steps, callback=cb)
    return m, cb

def evaluate(m, spec, hp, a, b, mu=MU_SC, sd=SD_SC):
    """Run the policy deterministically over days a..b-1 (gross returns, turnover, weights)."""
    sc, raw = ctx(a, b, mu, sd)
    if spec["kind"] == "orig":
        env = BasePortfolioEnv(sc, raw, alpha=hp["alpha_o"], beta=hp["beta_o"], tc=0.)
    else:
        env = AttentionPortfolioEnv(sc, raw, alpha=hp["alpha_dd"], beta=0., tc=0.,
                                    t_max=hp["tmax"], use_band=bool(spec["band"]))
    obs, _ = env.reset(); g, tv, ws = [], [], []; done = False
    while not done:
        act, _ = m.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act); done = term or trunc
        if info:
            g.append(info["r_net"]); tv.append(info["tv"]); ws.append(info["w"])
    assert len(g) == b - a, f"evaluation length {len(g)} != {b - a}"      # [FIX-EVAL]
    return np.array(g, np.float64), np.array(tv, np.float64), np.array(ws)

# ═══════════════════════════════════════════════════════════════════════════ #
#  Performance metrics  [FIX-NET]                                             #
# ═══════════════════════════════════════════════════════════════════════════ #
def sharpe_d(x):                       # daily, ddof=1
    return float(x.mean() / (x.std(ddof=1) + 1e-12))

def perf(g, tv, rf, tc=TC_EVAL):
    net = g - tc * tv
    ex, ex_g = net - rf, g - rf
    cum = np.cumprod(1 + net); neg = ex[ex < 0]
    return dict(
        sharpe_net=sharpe_d(ex) * np.sqrt(252),
        sharpe_net_rf0=sharpe_d(net) * np.sqrt(252),
        sharpe_gross=sharpe_d(ex_g) * np.sqrt(252),
        sortino=float(ex.mean() / (neg.std(ddof=1) + 1e-12) * np.sqrt(252)) if len(neg) > 1 else 0.,
        mdd=float(np.min(cum / np.maximum.accumulate(cum)) - 1),
        ann_ret=float(cum[-1] ** (252 / len(net)) - 1),
        ann_vol=float(net.std(ddof=1) * np.sqrt(252)),
        turnover=float(tv.mean()), cost_drag_ann=float(tv.mean() * tc * 252))

def summ(arr):
    arr = np.asarray(arr, float); n = len(arr)
    from scipy.stats import t as t_dist
    return dict(mean=float(arr.mean()), sd=float(arr.std(ddof=1)) if n > 1 else 0.,
                ci=float(t_dist.ppf(.975, n - 1) * arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.)

# ═══════════════════════════════════════════════════════════════════════════ #
#  Benchmarks  [FIX-BM]                                                       #
# ═══════════════════════════════════════════════════════════════════════════ #
def _cov_lw(h):
    try:
        from sklearn.covariance import LedoitWolf
        return LedoitWolf().fit(h).covariance_
    except Exception:
        return _shrink_cov(h, 0.1)

def _opt(obj):
    """[FIX-OPT] SLSQP with a rescaled objective.  The old call used the default ftol (1e-6) on objectives
    of order 1e-4 (MinVar, RiskParity), so it stopped at the equal-weight starting point."""
    x0 = np.full(N, 1 / N)
    scale = max(abs(float(obj(x0))), 1e-12)
    f = lambda w: float(obj(w)) / scale
    cons = {"type": "eq", "fun": lambda w: w.sum() - 1}
    best = None
    for start in (x0, np.array([.4, .15, .15, .15, .15]), np.array([.15, .15, .15, .15, .4])):
        res = minimize(f, start, method="SLSQP", bounds=[(W_LB, W_UB)] * N, constraints=cons,
                       options=dict(maxiter=1000, ftol=1e-12))
        if np.all(np.isfinite(res.x)) and abs(res.x.sum() - 1) < 1e-6 and (best is None or res.fun < best.fun):
            best = res
    return best.x if best is not None else x0

def w_ew(h, rf):      return np.full(N, 1 / N)
def w_minvar(h, rf):
    C = _cov_lw(h); return _opt(lambda w: w @ C @ w)
def w_rp(h, rf):
    C = _cov_lw(h)
    def obj(w):
        rc = w * (C @ w); rc = rc / (rc.sum() + 1e-18); return float(((rc - 1 / N) ** 2).sum())
    return _opt(obj)
def w_mv_sample(h, rf):
    mu = h.mean(0) - rf; C = np.cov(h.T)
    return _opt(lambda w: -(mu @ w) / (np.sqrt(w @ C @ w) + 1e-12))
def w_mv_shrink(h, rf):
    mu = 0.5 * h.mean(0) + 0.5 * h.mean() - rf; C = _cov_lw(h)
    return _opt(lambda w: -(mu @ w) / (np.sqrt(w @ C @ w) + 1e-12))

# name: (weight_fn, rebalance_every_days, band, lookback)
BENCH = {
    "EW-daily":           (w_ew, 1, None, LOOKBACK),
    "EW-monthly":         (w_ew, MONTH, None, LOOKBACK),
    "EW-band5":           (w_ew, 1, 0.05, LOOKBACK),
    "MinVar-monthly":     (w_minvar, MONTH, None, LOOKBACK),
    "RiskParity-monthly": (w_rp, MONTH, None, LOOKBACK),
    "MV-sample-monthly":  (w_mv_sample, MONTH, None, LOOKBACK),
    "MV-shrink-monthly":  (w_mv_shrink, MONTH, None, LOOKBACK),
    "MV-static":          (w_mv_sample, 10 ** 9, None, 10 ** 9),   # original: fit once, hold
}

def run_strategy(start, end, wfn, every, band, lookback, fit_from=0):
    """Weights are decided at the START of day t from returns strictly before t."""
    w = np.full(N, 1 / N); g, tvs = [], []
    for t in range(start, end):
        k = t - start; tv = 0.
        if band is not None:
            tgt = np.full(N, 1 / N)
            if np.max(np.abs(w - tgt)) > band:
                tv = float(np.abs(tgt - w).sum()); w = tgt
        elif k % every == 0:
            h = R_raw[max(fit_from, t - lookback):t].astype(np.float64)
            tgt = wfn(h, float(RF[max(fit_from, t - lookback):t].mean())) if len(h) > 30 else np.full(N, 1 / N)
            tv = float(np.abs(tgt - w).sum()); w = tgt
        r = float(w @ R_raw[t]); g.append(r); tvs.append(tv)
        w = w * (1 + R_raw[t]) / max(1e-6, 1 + r)
    return np.array(g), np.array(tvs)

def all_benchmarks(start, end, fit_from=0):
    out = {k: run_strategy(start, end, *v, fit_from=fit_from) for k, v in BENCH.items()}
    out["SPY"] = (R_raw[start:end, SPY_IDX].astype(np.float64), np.zeros(end - start))
    return out

if args.bench_only:                                                        # [BENCH-ONLY]
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    a_te, b_te = SEG["test"]; rf_te_b = RF[a_te:b_te]
    rows = []; ser = dict(rf=rf_te_b)
    for k, (g, tv) in all_benchmarks(a_te, b_te).items():
        p = perf(g, tv, rf_te_b); p["model"] = k; rows.append(p); ser["g_" + k] = g; ser["tv_" + k] = tv
    np.savez(os.path.join(OUT, "bench_only_series.npz"), **ser)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "tables", "bench_only_test.csv"), index=False)
    wrows = []; pos_ = WF_TRAIN_DAYS
    while pos_ + WF_TEST_DAYS <= n_ret:
        a0_, e0_ = pos_ - WF_TRAIN_DAYS, pos_ + WF_TEST_DAYS
        r_ = dict(window=f"{DATES[pos_].date()} → {DATES[e0_ - 1].date()}")
        for k, (g, tv) in all_benchmarks(pos_, e0_, fit_from=a0_).items():
            r_[k] = perf(g, tv, RF[pos_:e0_])["sharpe_net"]
        wrows.append(r_); pos_ += WF_STEP_DAYS
    pd.DataFrame(wrows).to_csv(os.path.join(OUT, "tables", "bench_only_walkforward.csv"), index=False)
    print(pd.DataFrame(rows)[["model", "sharpe_net", "sharpe_gross", "mdd", "turnover"]].round(4).to_string())
    print(pd.DataFrame(wrows).round(3).to_string())
    sys.exit(0)

# ═══════════════════════════════════════════════════════════════════════════ #
#  Statistical tests  [FIX-JK]                                                #
# ═══════════════════════════════════════════════════════════════════════════ #
def jk_memmel(r1, r2):
    """Jobson-Korkie with Memmel (2003) correction. DAILY Sharpe, NO sqrt(252) factor.
    z < 0  ⇔  Sharpe(r1) < Sharpe(r2)."""
    T = len(r1); s1, s2 = sharpe_d(r1), sharpe_d(r2); rho = np.corrcoef(r1, r2)[0, 1]
    var = (2 * (1 - rho) + 0.5 * (s1 ** 2 + s2 ** 2 - 2 * s1 * s2 * rho ** 2)) / T
    z = (s1 - s2) / np.sqrt(max(var, 1e-18))
    return float(z), float(2 * (1 - sp_norm.cdf(abs(z))))

def _lr_cov(V):
    T = V.shape[0]; L = int(np.floor(4 * (T / 100) ** (2 / 9)))
    S = V.T @ V / T
    for l in range(1, L + 1):
        G = V[l:].T @ V[:-l] / T; S = S + (1 - l / (L + 1)) * (G + G.T)
    return S

def _sr_diff_se(r1, r2):
    T = len(r1); Y = np.c_[r1, r2, r1 ** 2, r2 ** 2]; mu = Y.mean(0)
    m1, m2, g1, g2 = mu; s1 = max(g1 - m1 ** 2, 1e-18); s2 = max(g2 - m2 ** 2, 1e-18)
    d = m1 / np.sqrt(s1) - m2 / np.sqrt(s2)
    grad = np.array([g1 / s1 ** 1.5, -g2 / s2 ** 1.5, -m1 / (2 * s1 ** 1.5), m2 / (2 * s2 ** 1.5)])
    se = np.sqrt(max(grad @ _lr_cov(Y - mu) @ grad, 1e-18) / T)
    return d, se

def lw_test(r1, r2, B, block, seed=0):
    """Ledoit & Wolf (2008): studentised circular block bootstrap for a Sharpe difference
    (HAC standard errors).  Returns Δ(annualised), p-value, 95 % CI (annualised)."""
    T = len(r1); d, se = _sr_diff_se(r1, r2); rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block)); tstar = np.empty(B)
    for b in range(B):
        st = rng.integers(0, T, nb)
        idx = ((st[:, None] + np.arange(block)[None, :]) % T).ravel()[:T]
        db, seb = _sr_diff_se(r1[idx], r2[idx]); tstar[b] = abs(db - d) / seb
    p = (1 + np.sum(tstar >= abs(d / se))) / (B + 1)
    q = np.quantile(tstar, 0.95)
    k = np.sqrt(252)
    return float(d * k), float(p), [float((d - q * se) * k), float((d + q * se) * k)]

def deflated_sharpe(r, n_trials, var_trial_sr):
    """Bailey & López de Prado (2014); r = daily net excess returns."""
    T = len(r); sr = sharpe_d(r); g3 = skew(r); g4 = kurtosis(r, fisher=False); emc = 0.5772156649
    sr0 = np.sqrt(var_trial_sr) * ((1 - emc) * sp_norm.ppf(1 - 1 / n_trials)
                                   + emc * sp_norm.ppf(1 - 1 / (n_trials * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(sp_norm.cdf(z)), float(sr0 * np.sqrt(252))

# ═══════════════════════════════════════════════════════════════════════════ #
#  SECTION A — hyper-parameter grids on the validation set                    #
# ═══════════════════════════════════════════════════════════════════════════ #
HP = dict(alpha_o=0.1, beta_o=0.01, alpha_dd=0.0, tmax=0.05)
tr_sc, tr_raw = train_arrays(*SEG["train"])
rf_val = RF[SEG["val"][0]:SEG["val"][1]]

def val_sharpe(spec, hp, steps, seed):
    m, _ = fit(spec, tr_sc, tr_raw, steps, seed, hp)
    g, tv, _ = evaluate(m, spec, hp, *SEG["val"])
    return perf(g, tv, rf_val)["sharpe_net"]

log("\n[A] grid search on validation …")
grid_o = []
for al in CFG["ORIG_ALPHAS"]:
    for be in CFG["ORIG_BETAS"]:
        hp = dict(HP, alpha_o=al, beta_o=be)
        shs = [val_sharpe(SPECS["orig_base"], hp, CFG["GRID_STEPS"], s) for s in range(CFG["GRID_SEEDS"])]
        grid_o.append(dict(alpha=al, beta=be, mean=np.mean(shs), sd=np.std(shs, ddof=1) if len(shs) > 1 else 0.))
df_go = pd.DataFrame(grid_o).sort_values("mean", ascending=False); log(df_go.to_string(index=False))
HP["alpha_o"], HP["beta_o"] = float(df_go.iloc[0]["alpha"]), float(df_go.iloc[0]["beta"])

grid_a = []
for al in CFG["ATTN_ALPHAS"]:
    for tm in CFG["ATTN_TMAXS"]:
        hp = dict(HP, alpha_dd=al, tmax=tm)
        shs = [val_sharpe(SPECS[PROPOSED], hp, CFG["GRID_STEPS"], s) for s in range(CFG["GRID_SEEDS"])]
        grid_a.append(dict(alpha_dd=al, tmax=tm, mean=np.mean(shs), sd=np.std(shs, ddof=1) if len(shs) > 1 else 0.))
df_ga = pd.DataFrame(grid_a).sort_values("mean", ascending=False); log(df_ga.to_string(index=False))
HP["alpha_dd"], HP["tmax"] = float(df_ga.iloc[0]["alpha_dd"]), float(df_ga.iloc[0]["tmax"])
log(f"   selected HP: {HP}")
N_TRIALS = len(grid_o) + len(grid_a) + len(CFG["CKPTS"]) * len(SPECS)       # for the DSR
for nm, df in (("grid_orig", df_go), ("grid_attn", df_ga)):
    df.to_csv(os.path.join(OUT, "tables", f"table2_{nm}.csv"), index=False)

# ═══════════════════════════════════════════════════════════════════════════ #
#  SECTION B — checkpoint curves (1k … 50k[,200k]) + early stopping  [FIX-CKPT]
# ═══════════════════════════════════════════════════════════════════════════ #
log("\n[B] checkpoint curves on validation (all models, incl. untrained baseline) …")
ckpt_rows, BEST_STEPS = [], {}
for name, spec in SPECS.items():
    per = {c: [] for c in [0] + CFG["CKPTS"]}; actual = {}
    for s in range(CFG["CONV_SEEDS"]):
        m, cb = build(spec, tr_sc, tr_raw, s, HP)
        g, tv, _ = evaluate(m, spec, HP, *SEG["val"]); per[0].append(perf(g, tv, rf_val))   # untrained
        for c in CFG["CKPTS"]:
            m.learn(max(1, c - m.num_timesteps), callback=cb, reset_num_timesteps=False)
            actual[c] = int(m.num_timesteps)
            g, tv, _ = evaluate(m, spec, HP, *SEG["val"]); per[c].append(perf(g, tv, rf_val))
    best_c, best_v = CFG["CKPTS"][0], -np.inf
    for c, lst in per.items():
        v = float(np.mean([x["sharpe_net"] for x in lst]))
        ckpt_rows.append(dict(model=name, steps=c, steps_actual=actual.get(c, 0), val_sharpe=v,
                              val_sd=float(np.std([x["sharpe_net"] for x in lst], ddof=1)) if len(lst) > 1 else 0.,
                              turnover=float(np.mean([x["turnover"] for x in lst]))))
        if c > 0 and v > best_v: best_v, best_c = v, c
    BEST_STEPS[name] = best_c
    log(f"   {name:<22} best checkpoint {best_c:>7}  (val Sharpe {best_v:+.3f}; "
        f"untrained {np.mean([x['sharpe_net'] for x in per[0]]):+.3f})")
df_ck = pd.DataFrame(ckpt_rows); df_ck.to_csv(os.path.join(OUT, "tables", "table2b_checkpoints.csv"), index=False)

# ═══════════════════════════════════════════════════════════════════════════ #
#  SECTION C — final multi-seed evaluation on the TEST set                    #
# ═══════════════════════════════════════════════════════════════════════════ #
log("\n[C] final evaluation (train+val → test) …")
a_te, b_te = SEG["test"]; rf_te = RF[a_te:b_te]
tv_sc, tv_raw = train_arrays(0, I_VAL)
RES = {}                                    # name → dict(g=[seeds×T], tv=[seeds×T], w=[seeds×T×N], lam=[traces])
def run_final(name, spec, steps):
    r = dict(g=[], tv=[], w=[], lam=[])
    for s in range(CFG["FINAL_SEEDS"]):
        m, cb = fit(spec, tv_sc, tv_raw, steps, s, HP)
        g, tv, w = evaluate(m, spec, HP, a_te, b_te)
        r["g"].append(g); r["tv"].append(tv); r["w"].append(w)
        if cb is not None: r["lam"].append(cb.trace)
    for k in ("g", "tv", "w"): r[k] = np.array(r[k])
    RES[name] = r
    sh = [perf(r["g"][i], r["tv"][i], rf_te)["sharpe_net"] for i in range(len(r["g"]))]
    log(f"   {name:<22} steps={steps:>7}  net Sharpe {np.mean(sh):+.3f} ± {np.std(sh, ddof=1) if len(sh) > 1 else 0:.3f}"
        f"  turnover {r['tv'].mean():.4f}")
for name, spec in SPECS.items():
    run_final(name, spec, BEST_STEPS[name])
run_final("untrained_" + PROPOSED, SPECS[PROPOSED], 0)                  # untrained-policy baseline

BM = all_benchmarks(a_te, b_te)
log("   benchmarks (same days as the DRL models): " + ", ".join(BM))

# ═══════════════════════════════════════════════════════════════════════════ #
#  SECTION D — main table, cost sensitivity, tests                            #
# ═══════════════════════════════════════════════════════════════════════════ #
def seed_perf(name, tc=TC_EVAL):
    r = RES[name]; return [perf(r["g"][i], r["tv"][i], rf_te, tc) for i in range(len(r["g"]))]

main_rows = []
for name in RES:
    P = seed_perf(name); row = dict(model=name, n_days=b_te - a_te)
    for k in ("sharpe_net", "sharpe_net_rf0", "sharpe_gross", "sortino", "mdd", "ann_ret", "turnover", "cost_drag_ann"):
        row[k] = float(np.mean([p[k] for p in P]))
    s = summ([p["sharpe_net"] for p in P]); row.update(sharpe_sd=s["sd"], sharpe_ci95=s["ci"])
    main_rows.append(row)
for name, (g, tv) in BM.items():
    p = perf(g, tv, rf_te); main_rows.append(dict(model=name, n_days=b_te - a_te, **p))
df_main = pd.DataFrame(main_rows); df_main.to_csv(os.path.join(OUT, "tables", "table3_main.csv"), index=False)
log("\nTABLE 3 (net of 10 bp, excess of rf):\n" + df_main[["model", "sharpe_net", "sharpe_net_rf0", "sharpe_gross",
    "mdd", "turnover", "cost_drag_ann"]].round(4).to_string(index=False))

# cost sensitivity [C30]: turnover, cost drag, gross & net Sharpe at each cost
cost_rows = []
for tcb in (0, 5, 10, 20, 50):
    tc = tcb / 1e4
    for name in ("orig_base", PROPOSED, "attn|band1|lag1|d16"):
        P = seed_perf(name, tc)
        cost_rows.append(dict(model=name, tc_bps=tcb, turnover=np.mean([p["turnover"] for p in P]),
                              cost_drag_ann=np.mean([p["cost_drag_ann"] for p in P]),
                              sharpe_gross=np.mean([p["sharpe_gross"] for p in P]),
                              sharpe_net=np.mean([p["sharpe_net"] for p in P])))
    for name in ("EW-daily", "EW-monthly", "MV-static"):
        g, tv = BM[name]; p = perf(g, tv, rf_te, tc)
        cost_rows.append(dict(model=name, tc_bps=tcb, turnover=p["turnover"], cost_drag_ann=p["cost_drag_ann"],
                              sharpe_gross=p["sharpe_gross"], sharpe_net=p["sharpe_net"]))
df_cost = pd.DataFrame(cost_rows); df_cost.to_csv(os.path.join(OUT, "tables", "table3b_cost_sensitivity.csv"), index=False)
log("\nCOST SENSITIVITY:\n" + df_cost.round(4).to_string(index=False))

# seed-averaged NET excess series (what the tests use) [C22]
def seed_avg_net(name):
    r = RES[name]; return (r["g"] - TC_EVAL * r["tv"]).mean(0) - rf_te
def bm_net(name):
    g, tv = BM[name]; return g - TC_EVAL * tv - rf_te

x = seed_avg_net(PROPOSED); test_rows = []
rivals = {**{k: bm_net(k) for k in BM}, "orig_base": seed_avg_net("orig_base"),
          **{k: seed_avg_net(k) for k in FACTORIAL if k != PROPOSED},
          "untrained_" + PROPOSED: seed_avg_net("untrained_" + PROPOSED)}
for nm, y in rivals.items():
    z, pj = jk_memmel(x, y)
    d, pl, ci = lw_test(x, y, CFG["BOOT_B"], CFG["BOOT_BLOCK"])
    test_rows.append(dict(comparison=f"{PROPOSED} vs {nm}", sharpe_prop=sharpe_d(x) * np.sqrt(252),
                          sharpe_other=sharpe_d(y) * np.sqrt(252), delta=d, JK_z=z, JK_p=pj,
                          LW_p=pl, LW_ci_lo=ci[0], LW_ci_hi=ci[1]))
df_tests = pd.DataFrame(test_rows); df_tests.to_csv(os.path.join(OUT, "tables", "table4_tests.csv"), index=False)
log("\nTABLE 4 — z<0 means the proposed model is BELOW the comparator:\n" + df_tests.round(4).to_string(index=False))

# seed-level paired tests + factorial main effects [C22, C37]
def seed_vec(name, key): return np.array([p[key] for p in seed_perf(name)])
eff_rows = []
for key in ("sharpe_net", "turnover"):
    for fac in ("attn", "band", "lag"):
        on = np.mean([seed_vec(c, key) for c in FACTORIAL if f"{fac}1" in c or (fac == "attn" and c.startswith("attn"))], 0)
        off = np.mean([seed_vec(c, key) for c in FACTORIAL if (f"{fac}0" in c) or (fac == "attn" and c.startswith("mlp"))], 0)
        diff = on - off
        t_p = ttest_rel(on, off).pvalue if len(diff) > 1 else np.nan
        try: w_p = wilcoxon(diff).pvalue if len(diff) > 5 else np.nan
        except Exception: w_p = np.nan
        eff_rows.append(dict(metric=key, factor=fac, effect=float(diff.mean()), sd=float(diff.std(ddof=1)) if len(diff) > 1 else 0.,
                             paired_t_p=float(t_p), wilcoxon_p=float(w_p)))
df_eff = pd.DataFrame(eff_rows); df_eff.to_csv(os.path.join(OUT, "tables", "table_ablation_main_effects.csv"), index=False)
log("\nFACTORIAL MAIN EFFECTS (on − off, paired by seed):\n" + df_eff.round(4).to_string(index=False))

a_ = seed_vec(PROPOSED, "sharpe_net"); b_ = seed_vec("orig_base", "sharpe_net")
seed_test = dict(mean_diff=float((a_ - b_).mean()),
                 paired_t_p=float(ttest_rel(a_, b_).pvalue) if len(a_) > 1 else None)
log(f"   seed-level proposed − orig_base: {seed_test}")
trial_srs = [sharpe_d(seed_avg_net(k)) for k in RES]
dsr, sr0 = deflated_sharpe(x, N_TRIALS, np.var(trial_srs, ddof=1) if len(trial_srs) > 1 else 1e-6)
log(f"   Deflated Sharpe prob. (proposed): {dsr:.3f}  (benchmark SR0={sr0:.2f}, trials={N_TRIALS})")

# hypotheses  (H1/H2 vs NET benchmarks, [C33]) — evaluated with the LW p-values
def row_for(nm): return df_tests[df_tests.comparison.str.endswith("vs " + nm)].iloc[0]
HYP = {}
for h, nm in (("H1_vs_EW-daily-net", "EW-daily"), ("H1_vs_EW-monthly-net", "EW-monthly"),
              ("H2_vs_MV-static-net", "MV-static"), ("H2_vs_MV-shrink-monthly-net", "MV-shrink-monthly"),
              ("H4_vs_orig_base", "orig_base"), ("H5_vs_mlp_same_reward", "mlp|band1|lag1")):
    r = row_for(nm); HYP[h] = dict(delta=r.delta, LW_p=r.LW_p, supported=bool(r.delta > 0 and r.LW_p < 0.05))
HYP["H3_turnover_lower_than_orig"] = dict(
    proposed=float(RES[PROPOSED]["tv"].mean()), orig=float(RES["orig_base"]["tv"].mean()),
    supported=bool(RES[PROPOSED]["tv"].mean() < RES["orig_base"]["tv"].mean()))
log("\nHYPOTHESES:\n" + json.dumps(HYP, indent=1, default=float))

# ═══════════════════════════════════════════════════════════════════════════ #
#  SECTION E — MDD paradox diagnostics  [FIX-MDD]                             #
# ═══════════════════════════════════════════════════════════════════════════ #
ew_net = BM["EW-daily"][0] - TC_EVAL * BM["EW-daily"][1]
c_ew = np.cumprod(1 + ew_net); dd_ew = c_ew / np.maximum.accumulate(c_ew) - 1
trough = int(np.argmin(dd_ew)); lo, hi = max(0, trough - 10), min(len(dd_ew), trough + 10)
rep = int(np.argmin(np.abs(np.array([perf(RES[PROPOSED]["g"][i], RES[PROPOSED]["tv"][i], rf_te)["sharpe_net"]
                                     for i in range(len(RES[PROPOSED]["g"]))]) - np.median(
    [perf(RES[PROPOSED]["g"][i], RES[PROPOSED]["tv"][i], rf_te)["sharpe_net"] for i in range(len(RES[PROPOSED]["g"]))]))))
W_rep = RES[PROPOSED]["w"][rep]
diag = dict(ew_trough_date=str(DATES[a_te + trough].date()), ew_mdd=float(dd_ew.min()),
            avg_weights_all=dict(zip(TICKERS, W_rep.mean(0).round(3).tolist())),
            avg_weights_around_ew_trough=dict(zip(TICKERS, W_rep[lo:hi].mean(0).round(3).tolist())),
            avg_abs_dev_from_EW=float(np.abs(W_rep - 1 / N).mean()),
            risky_share_mean=float(W_rep[:, [1, 4]].sum(1).mean()),
            risky_share_min=float(W_rep[:, [1, 4]].sum(1).min()))
for nm in ("orig_base", PROPOSED):
    r_ = RES[nm]["g"].mean(0) - TC_EVAL * RES[nm]["tv"].mean(0)
    roll = pd.Series(r_).rolling(21).apply(lambda v: v.mean() / (v.std(ddof=1) + 1e-12) * np.sqrt(252)).dropna()
    c_ = np.cumprod(1 + r_); dd_ = c_ / np.maximum.accumulate(c_) - 1
    diag[f"{nm}_rolling21_sharpe_sd"] = float(roll.std()); diag[f"{nm}_ulcer_index"] = float(np.sqrt((dd_ ** 2).mean()))
roll_ew = pd.Series(ew_net).rolling(21).apply(lambda v: v.mean() / (v.std(ddof=1) + 1e-12) * np.sqrt(252)).dropna()
diag["EW_rolling21_sharpe_sd"] = float(roll_ew.std()); diag["EW_ulcer_index"] = float(np.sqrt((dd_ew ** 2).mean()))
log("\nMDD DIAGNOSTIC:\n" + json.dumps(diag, indent=1))

# ═══════════════════════════════════════════════════════════════════════════ #
#  SECTION F — walk-forward  [FIX-WF]                                         #
# ═══════════════════════════════════════════════════════════════════════════ #
log(f"\n[F] walk-forward (nested selection = {WF_NESTED}, seeds = {CFG['WF_SEEDS']}) …")
def wf_select(spec, pos):
    """pick (alpha, steps) using ONLY data before `pos` (inner 75/25 split of the window)."""
    a0 = pos - WF_TRAIN_DAYS; cut = a0 + int(0.75 * WF_TRAIN_DAYS)
    mu = R_raw[a0:cut].mean(0); sd = np.where(R_raw[a0:cut].std(0) == 0, 1, R_raw[a0:cut].std(0))
    sc, raw = train_arrays(a0, cut, mu, sd); best = (-np.inf, None)
    alphas = CFG["WF_ATTN_ALPHAS"] if spec["kind"] != "orig" else CFG["WF_ALPHAS"]
    for al in alphas:
        hp = dict(HP, alpha_o=al, alpha_dd=al)
        sc_acc = {c: [] for c in CFG["WF_CANDS"]}
        for s in range(2 if not args.quick else 1):
            m, cb = build(spec, sc, raw, s, hp)
            for c in CFG["WF_CANDS"]:
                m.learn(max(1, c - m.num_timesteps), callback=cb, reset_num_timesteps=False)
                g, tv, _ = evaluate(m, spec, hp, cut, pos, mu, sd)
                sc_acc[c].append(perf(g, tv, RF[cut:pos])["sharpe_net"])
        for c, v in sc_acc.items():
            if np.mean(v) > best[0]: best = (np.mean(v), (al, c))
    return best[1]

wf_rows = []; pos = WF_TRAIN_DAYS
while pos + WF_TEST_DAYS <= n_ret:
    a0, e0 = pos - WF_TRAIN_DAYS, pos + WF_TEST_DAYS
    mu = R_raw[a0:pos].mean(0); sd = np.where(R_raw[a0:pos].std(0) == 0, 1, R_raw[a0:pos].std(0))
    sc_w, raw_w = train_arrays(a0, pos, mu, sd)
    row = dict(window=f"{DATES[pos].date()} → {DATES[e0 - 1].date()}")
    for nm in ("orig_base", PROPOSED):
        spec = SPECS[nm]
        al, steps = wf_select(spec, pos) if WF_NESTED else (HP["alpha_o"] if nm == "orig_base" else HP["alpha_dd"],
                                                            CFG["WF_CANDS"][min(1, len(CFG["WF_CANDS"]) - 1)])
        hp = dict(HP, alpha_o=al, alpha_dd=al); shs = []
        for s in range(CFG["WF_SEEDS"]):
            m, _ = fit(spec, sc_w, raw_w, steps, s, hp)
            g, tv, _ = evaluate(m, spec, hp, pos, e0, mu, sd)
            shs.append(perf(g, tv, RF[pos:e0])["sharpe_net"])
        row[nm] = float(np.mean(shs)); row[nm + "_sd"] = float(np.std(shs, ddof=1)) if len(shs) > 1 else 0.
        row[nm + "_cfg"] = f"alpha={al}, steps={steps}"
    bw = all_benchmarks(pos, e0, fit_from=a0)           # same cost, same days, history ≥ window start
    for k, (g, tv) in bw.items(): row[k] = perf(g, tv, RF[pos:e0])["sharpe_net"]
    wf_rows.append(row); log("   " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}))
    pos += WF_STEP_DAYS
df_wf = pd.DataFrame(wf_rows); df_wf.to_csv(os.path.join(OUT, "tables", "table5_walkforward.csv"), index=False)

# ═══════════════════════════════════════════════════════════════════════════ #
#  SECTION G — figures (file names follow the paper's figure numbers)         #
# ═══════════════════════════════════════════════════════════════════════════ #
log("\n[G] figures …")
FIG = os.path.join(OUT, "figures"); idx = np.arange(b_te - a_te)
cum = lambda r: np.cumprod(1 + r)
def net_mean(nm): return (RES[nm]["g"] - TC_EVAL * RES[nm]["tv"]).mean(0)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))                                  # Fig 2
for ax, nm, ttl in ((axes[0], "orig_base", "Base PPO"), (axes[1], PROPOSED, "Attention + band + Lagrangian")):
    d = df_ck[df_ck.model == nm]
    ax.errorbar(d.steps.clip(lower=100), d.val_sharpe, yerr=d.val_sd, marker="o", lw=2, capsize=3)
    ax.set_xscale("log"); ax.set_title(f"Convergence — {ttl}", fontsize=12)
    ax.set_xlabel("Training steps (0 = untrained, plotted at 100)", fontsize=11)
    ax.set_ylabel("Validation net Sharpe", fontsize=11); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_convergence.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(11, 4))                                          # Fig 3
for nm, lbl, ls in ((PROPOSED, "Attention+band+Lagr. (proposed)", "-"), ("orig_base", "Base PPO", "--")):
    ax.plot(idx, cum(net_mean(nm)), ls=ls, lw=1.8, label=lbl)
for nm, ls in (("EW-daily", ":"), ("EW-monthly", "-."), ("MV-static", ":"), ("SPY", ":")):
    ax.plot(idx, cum(BM[nm][0] - TC_EVAL * BM[nm][1]), ls=ls, lw=1.2, label=nm + " (net)")
ax.set_title("Cumulative Return — Test Set (net of 10 bp)", fontsize=13)
ax.set_xlabel("Test day", fontsize=11); ax.set_ylabel("Portfolio value (start=1)", fontsize=12); ax.legend(fontsize=9)
ax.grid(alpha=0.3); plt.tight_layout(); plt.savefig(f"{FIG}/fig3_cumret.png", dpi=200); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)                      # Fig 4
for ax, (r_, lbl) in zip(axes, ((net_mean(PROPOSED), "Attention+band+Lagr."), (net_mean("orig_base"), "Base PPO"), (ew_net, "EW-daily"))):
    c = cum(r_); dd = c / np.maximum.accumulate(c) - 1
    ax.fill_between(idx, dd, 0, alpha=0.4); ax.set_title(f"Drawdown — {lbl}", fontsize=12); ax.grid(alpha=0.3)
    ax.set_xlabel("Test day", fontsize=11)
axes[0].set_ylabel("Drawdown", fontsize=11); plt.tight_layout(); plt.savefig(f"{FIG}/fig4_drawdown.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(11, 4))                                          # Fig 5
for r_, lbl, ls in ((net_mean(PROPOSED), "Attention+band+Lagr.", "-"), (net_mean("orig_base"), "Base PPO", "--"), (ew_net, "EW-daily", ":")):
    ax.plot(pd.Series(r_).rolling(21).apply(lambda v: v.mean() / (v.std(ddof=1) + 1e-12) * np.sqrt(252)).values, ls=ls, lw=1.5, label=lbl)
ax.axhline(0, color="k", lw=0.8, ls="--"); ax.set_title("Rolling 21-Day Sharpe (Test Set)", fontsize=13)
ax.set_xlabel("Test day", fontsize=11); ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig5_rolling_sharpe.png", dpi=200); plt.close()

if not df_wf.empty:                                                              # Fig 6
    fig, ax = plt.subplots(figsize=(13, 4)); xs = np.arange(len(df_wf))
    for col, mk in ((PROPOSED, "o"), ("orig_base", "s"), ("EW-daily", "^"), ("EW-monthly", "v"), ("MV-static", "d"), ("SPY", "x")):
        ax.plot(xs, df_wf[col], marker=mk, lw=1.5, label=col)
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(xs); ax.set_xticklabels(df_wf.window, rotation=30, ha="right")
    ax.set_title("Walk-Forward Net Sharpe @ 10 bp (excess of rf)", fontsize=13); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{FIG}/fig6_walkforward.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(10, 6))                                          # Fig 7
names = FACTORIAL + ["orig_base", "untrained_" + PROPOSED, "EW-daily", "EW-monthly", "MV-static", "SPY"]
vals = [df_main.set_index("model").loc[n, "sharpe_net"] for n in names]
ax.barh(names, vals, color=["tab:blue" if n == PROPOSED else "tab:gray" for n in names]); ax.axvline(0, color="k", lw=0.8)
ax.set_title("Factorial Ablation — Net Sharpe @ 10 bp (Test Set)", fontsize=13); ax.grid(axis="x", alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig7_ablation.png", dpi=200); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(13, 4))                                  # Fig 8 (+ weight path)
axes[0].bar(TICKERS, RES[PROPOSED]["w"].mean((0, 1)), label="Attention (10-seed mean)", alpha=.8)
axes[0].plot(TICKERS, RES["orig_base"]["w"].mean((0, 1)), "ks--", label="Base PPO"); axes[0].axhline(1 / N, color="r", ls="--")
axes[0].set_title("Average test weights", fontsize=12); axes[0].legend(fontsize=9); axes[0].grid(axis="y", alpha=0.3)
axes[1].stackplot(idx, W_rep.T, labels=TICKERS); axes[1].axvline(trough, color="k", ls="--", lw=1)
axes[1].set_title("Weight path (median seed); dashed = EW drawdown trough", fontsize=12)
axes[1].set_xlabel("Test day", fontsize=11); axes[1].legend(fontsize=8, loc="upper left")
plt.tight_layout(); plt.savefig(f"{FIG}/fig8_weights.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(8, 4.5))                                         # Fig 9 cost sensitivity
for nm in ("orig_base", PROPOSED, "EW-daily", "EW-monthly", "MV-static"):
    d = df_cost[df_cost.model == nm]; ax.plot(d.tc_bps, d.sharpe_net, marker="o", label=nm)
ax.set_xlabel("Transaction cost (bp per unit turnover)", fontsize=11); ax.set_ylabel("Net Sharpe", fontsize=11)
ax.set_title("Cost sensitivity", fontsize=13); ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig9_cost_sensitivity.png", dpi=200); plt.close()

# ═══════════════════════════════════════════════════════════════════════════ #
#  SECTION H — save everything + manifest  [FIX-REPRO]                        #
# ═══════════════════════════════════════════════════════════════════════════ #
lam_trace = {k: v["lam"][0] for k, v in RES.items() if v["lam"]}
manifest = dict(
    script=os.path.basename(__file__), argv=sys.argv[1:], date=time.strftime("%Y-%m-%d %H:%M:%S"),
    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__,
    sb3=__import__("stable_baselines3").__version__, config=CFG, selected_hp=HP, best_steps=BEST_STEPS,
    constants=dict(N_STEPS=N_STEPS, GAMMA=GAMMA, GAE_LAM=GAE_LAM, LR=LR, BATCH=BATCH_SIZE, ENT=ENT_COEF,
                   ETA_LAM=ETA_LAM, DELTA_MAX=DELTA_MAX, W_LB=W_LB, W_UB=W_UB, TC_TRAIN=TC_TRAIN, TC_EVAL=TC_EVAL,
                   LOOKBACK=LOOKBACK, MONTH=MONTH, HIST=HIST),
    risk_free=RF_SRC, btc_shift=args.btc_shift, synthetic=args.synthetic, data_sha256=data_files,
    split={k: dict(n=b - a, start=str(DATES[a].date()), end=str(DATES[b - 1].date())) for k, (a, b) in SEG.items()},
    benchmark_spec=dict(lookback_days=LOOKBACK, monthly_days=MONTH, bounds=[W_LB, W_UB], long_only=True,
                        covariance="Ledoit-Wolf (sklearn) for MinVar/RP/MV-shrink; sample for MV-sample/MV-static",
                        mv_objective="max Sharpe on excess returns", mv_static="fit once on train+val, held"),
    n_trials_for_dsr=N_TRIALS, deflated_sharpe_prob=dsr, seed_level_test=seed_test, hypotheses=HYP,
    mdd_diagnostic=diag, runtime_min=(time.time() - T0_ALL) / 60)
json.dump(dict(manifest=manifest, lambda_trace=lam_trace), open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
np.savez_compressed(os.path.join(OUT, "test_series.npz"), dates=DATES[a_te:b_te].astype(str).values, rf=rf_te,
                    **{k.replace("|", "_"): v["g"] for k, v in RES.items()},
                    **{("tv_" + k.replace("|", "_")): v["tv"] for k, v in RES.items()})
log(f"\nDONE in {(time.time() - T0_ALL) / 60:.1f} min → {OUT}/ (results.json, tables/*.csv, figures/*.png, test_series.npz)")
