import sys, json, base64, time, numpy as np, pandas as pd
import pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from ml.training.diffusion_np import *
from ml.baselines.imputation import make_mask, linear_interp, knn_impute, calibrate_sigma, gaussian_samples
from ml.evaluation.crps import crps_samples, crps_deterministic, ncrps, train_scale
SEED = 2026; rng = np.random.default_rng(SEED)
T5 = ['AAPL', 'MSFT', 'AMZN', 'JPM', 'XOM']
df = pd.read_csv(str(ROOT / 'data/raw/prices-split-adjusted.csv')); df = df[df.symbol.isin(T5)]
piv = {c: df.pivot(index='date', columns='symbol', values=c)[T5] for c in ['open', 'high', 'low', 'close']}
dates = list(piv['close'].index); C = piv['close'].values
R = np.diff(np.log(C), axis=0); rd = dates[1:]; n = len(R)
i_tr, i_va = int(.6 * n), int(.8 * n)
mu, sd = R[:i_tr].mean(0), R[:i_tr].std(0)                  # normalisation: TRAIN ONLY
Z = (R - mu) / sd; Z = np.clip(Z, -6, 6)
L, P = 24, 20
STEPS_C, STEPS_T = int(sys.argv[1]), int(sys.argv[2])
logs = {'csdi': [], 'tg': []}
import os, pickle
CK = str(ROOT / 'data/checkpoints/ckpt.pkl')
if os.path.exists(CK) and os.environ.get('STAGE') != 'train':
    st = pickle.load(open(CK, 'rb')); logs = st['logs']
    csdi = MLP([3 * L * 5 + 16, 192, 192, L * 5], np.random.default_rng(0)); csdi.load(st['csdi'])
    tg = MLP([5 + P * 5 + 16, 96, 96, 5], np.random.default_rng(0)); tg.load(st['tg'])
else:
    csdi = train_csdi(Z[:i_tr], Z[i_tr:i_va], L, STEPS_C, np.random.default_rng(SEED), logs['csdi'])
    tg = train_tg(Z[:i_tr], Z[i_tr - P:i_va], P, STEPS_T, np.random.default_rng(SEED + 1), logs['tg'])
    pickle.dump({'csdi': csdi.state(), 'tg': tg.state(), 'logs': logs}, open(CK, 'wb'))
    if os.environ.get('STAGE') == 'train': print('TRAINED'); sys.exit(0)

# ---------- imputation benchmark (test split, identical masks for all models) ----------
test = R[i_va:]; test = test[: (len(test) // L) * L]; val = R[i_tr:i_va]; train = R[:i_tr]
scale = train_scale(train); NS = 50; rows = []
for kind in ['random', 'block']:
  for rate in [0.1, 0.2, 0.3, 0.5]:
    for seed in range(5):
        mv = make_mask(val.shape, rate, kind, seed + 10000)
        sig = {'linear': calibrate_sigma((linear_interp(val, mv) - val)[mv]), 'knn': calibrate_sigma((knn_impute(val, mv) - val)[mv])}
        mt = make_mask(test.shape, rate, kind, seed); y = test
        preds = {'linear': linear_interp(test, mt), 'knn': knn_impute(test, mt)}
        sm = {}
        for nm, p in preds.items():
            sm[nm] = ('det', p); sm[nm + '_cal'] = ('smp', gaussian_samples(p, sig[nm], NS, seed))
        r2 = np.random.default_rng(seed * 100 + int(rate * 10))
        cs = np.zeros((NS,) + test.shape)
        for w in range(len(test) // L):
            sl = slice(w * L, (w + 1) * L); hide = mt[sl]
            if hide.any():
                zs = (np.clip((test[sl] - mu) / sd, -6, 6))
                cs[:, sl] = csdi_impute(csdi, zs, hide, NS, r2) * sd + mu
            else: cs[:, sl] = test[sl]
        sm['csdi'] = ('smp', cs)
        for nm, (k, v) in sm.items():
            c = crps_deterministic(v, y) if k == 'det' else crps_samples(v, y)
            for j, tk in enumerate(T5 + ['ALL']):
                m = mt[:, j] if tk != 'ALL' else mt
                cc = c[:, j][m] if tk != 'ALL' else c[mt]
                rows.append([nm, kind, rate, seed, tk, float(cc.mean()), float(cc.mean() / scale)])
    print('imp', kind, rate, flush=True)

# ---------- forecasting evaluation ----------
def ewma_sigma(r, lam=0.94):
    v = np.var(r[:50], 0); out = np.zeros_like(r)
    for t in range(len(r)): out[t] = np.sqrt(v); v = lam * v + (1 - lam) * r[t] ** 2
    return out
SIG = ewma_sigma(R)   # SIG[t] = vol forecast for r[t] using data before t
res = {'1d': {k: [] for k in ['timegrad_lite', 'bootstrap', 'ewma_gaussian']}, '5d': {k: [] for k in ['timegrad_lite', 'bootstrap', 'ewma_gaussian']}}
cov = {k: [] for k in ['timegrad_lite', 'bootstrap', 'ewma_gaussian']}; NF = 100
rf = np.random.default_rng(99); trn = R[:i_tr]
scale1 = np.abs(trn).mean(); cs5 = np.array([trn[i:i + 5].sum(0) for i in range(len(trn) - 4)]); scale5 = np.abs(cs5).mean()
origins = list(range(i_va, n - 5, 2))
for t in origins:
    ctx = Z[t - P:t]
    s_tg = tg_forecast(tg, ctx, 5, NF, rf) * sd + mu                         # (NF,5,K) joint scenarios
    bi = rf.integers(0, len(trn), (NF, 5)); s_bs = trn[bi]
    s_ew = mu + SIG[t] * rf.standard_normal((NF, 5, 5)) * np.sqrt(np.arange(1, 2))[0]   # 1-day sigma; scaled below
    s_ew = np.stack([mu + SIG[t] * rf.standard_normal((NF, 5)) for _ in range(5)], 1)
    y1, y5 = R[t], R[t:t + 5].sum(0)
    for nm, s in [('timegrad_lite', s_tg), ('bootstrap', s_bs), ('ewma_gaussian', s_ew)]:
        res['1d'][nm].append(crps_samples(s[:, 0], y1) / scale1)
        res['5d'][nm].append(crps_samples(s.sum(1), y5) / scale5)
        lo, hi = np.quantile(s[:, 0], [.05, .95], 0); cov[nm].append(((y1 >= lo) & (y1 <= hi)).mean())
    if (t - i_va) % 40 == 0: print('fc', t, flush=True)
fc = {h: {nm: {'ncrps': float(np.mean(v)), 'se': float(np.std(np.mean(v, 1)) / np.sqrt(len(v)))} for nm, v in d.items()} for h, d in res.items()}
fc['coverage90_1d'] = {k: float(np.mean(v)) for k, v in cov.items()}; fc['n_origins'] = len(origins)

def b64(a): return base64.b64encode(np.asarray(a, '<f4').tobytes()).decode()
def pack(net): return {'sizes': [net.W[0].shape[0]] + [w.shape[1] for w in net.W], 'W': [b64(w) for w in net.W], 'b': [b64(b) for b in net.b]}
out = {'meta': {'assets': T5, 'mu': mu.tolist(), 'sd': sd.tolist(), 'T': T_DIFF, 'beta': BETA.tolist(), 'L': L, 'P': P, 'seed': SEED,
        'ret_dates': rd, 'split': {'train': [rd[0], rd[i_tr - 1]], 'val': [rd[i_tr], rd[i_va - 1]], 'test': [rd[i_va], rd[-1]]},
        'i_tr': i_tr, 'i_va': i_va, 'steps': {'csdi': STEPS_C, 'tg': STEPS_T}, 'scale_imp': float(scale), 'ns': NS},
       'csdi': pack(csdi), 'tg': pack(tg), 'imp_rows': rows, 'fc': fc, 'logs': logs}
json.dump(out, open(str(ROOT / 'web/data/models.json'), 'w'), separators=(',', ':'))
print('DONE', json.dumps(fc)[:600])
