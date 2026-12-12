"""Hansen (2005) SPA test: is the proposed model outperformed (mean net excess return) by any comparator?
Usage: python spa_test.py test_series.npz bench_only_series.npz"""
import sys, numpy as np
z = np.load(sys.argv[1], allow_pickle=True); B = np.load(sys.argv[2]); TC = 1e-3; rf = z["rf"]
net = lambda k: (z[k] - TC * z["tv_" + k]).mean(0) - rf
x = net("attn_band1_lag1")
riv = {n: B["g_" + n] - TC * B["tv_" + n] - rf for n in ["EW-daily", "EW-monthly", "EW-band5", "MinVar-monthly", "RiskParity-monthly",
       "MV-sample-monthly", "MV-shrink-monthly", "MV-static", "SPY"]}
for n in ["orig_base", "mlp_band1_lag1", "mlp_band1_lag0", "mlp_band0_lag1", "mlp_band0_lag0", "untrained_attn_band1_lag1"]: riv[n] = net(n)
D = np.array([r - x for r in riv.values()]).T; n, K = D.shape; dbar = D.mean(0)
rng = np.random.default_rng(0); Bn = 5000; q = 1 / 21
def sb():
    idx = np.empty(n, int); idx[0] = rng.integers(n)
    for t in range(1, n): idx[t] = rng.integers(n) if rng.random() < q else (idx[t - 1] + 1) % n
    return idx
bs = np.array([D[sb()].mean(0) for _ in range(Bn)]); om = np.sqrt(n) * bs.std(0, ddof=1)
T = max(np.max(np.sqrt(n) * dbar / om), 0); An = np.sqrt(om ** 2 / n * 2 * np.log(np.log(n)))
for nm, mu in (("lower", np.minimum(dbar, 0)), ("consistent", dbar * (dbar <= -An)), ("upper", np.zeros(K))):
    Ts = np.maximum(np.max(np.sqrt(n) * (bs - dbar + mu) / om, axis=1), 0); print(nm, "p =", round(float((Ts >= T).mean()), 4))
print("T =", round(T, 3), {k: round(float(np.sqrt(n) * dbar[i] / om[i]), 2) for i, k in enumerate(riv)})
