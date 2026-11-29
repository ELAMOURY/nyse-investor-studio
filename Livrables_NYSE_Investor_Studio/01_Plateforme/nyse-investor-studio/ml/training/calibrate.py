"""Calibration conforme (CQR) des intervalles 5-95 % du prévisionniste, par titre et par horizon (1..10 jours).
Offsets estimés sur la VALIDATION uniquement ; couverture évaluée sur le TEST. Écrit la clé `calib` de web/data/models.json."""
import sys, json, pickle, pathlib, math, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from ml.training.diffusion_np import MLP, tg_forecast
T5 = ['AAPL', 'MSFT', 'AMZN', 'JPM', 'XOM']; H, NF, P, LEVEL = 10, 100, 20, 0.9
df = pd.read_csv(ROOT / 'data/raw/prices-split-adjusted.csv'); df = df[df.symbol.isin(T5)]
C = df.pivot(index='date', columns='symbol', values='close')[T5].values
R = np.diff(np.log(C), axis=0); n = len(R); i_tr, i_va = int(.6 * n), int(.8 * n)
mu, sd = R[:i_tr].mean(0), R[:i_tr].std(0); Z = np.clip((R - mu) / sd, -6, 6)
st = pickle.load(open(ROOT / 'data/checkpoints/ckpt.pkl', 'rb')); tg = MLP([5 + P * 5 + 16, 96, 96, 5], np.random.default_rng(0)); tg.load(st['tg'])
def collect(origins, seed):
    rng = np.random.default_rng(seed); Q, Y = [], []
    for t in origins:
        cum = np.cumsum(tg_forecast(tg, Z[t - P:t], H, NF, rng) * sd + mu, 1)
        Q.append(np.quantile(cum, [.05, .95], 0)); Y.append(np.cumsum(R[t:t + H], 0))
    return np.array(Q), np.array(Y)
Qv, Yv = collect(range(i_tr + P, i_va - H, 2), 1); print('val origins', len(Qv), flush=True)
score = np.maximum(Qv[:, 0] - Yv, Yv - Qv[:, 1]); nv = len(score); k = min(nv, math.ceil((nv + 1) * LEVEL))
delta = np.sort(score, 0)[k - 1]                                   # (H, 5)
Qt, Yt = collect(range(i_va, n - H, 2), 2); print('test origins', len(Qt), flush=True)
raw = ((Yt >= Qt[:, 0]) & (Yt <= Qt[:, 1])).mean((0, 2))
cal = ((Yt >= Qt[:, 0] - delta) & (Yt <= Qt[:, 1] + delta)).mean((0, 2))
w_raw = (Qt[:, 1] - Qt[:, 0]).mean((0, 2)); w_cal = w_raw + 2 * delta.mean(1)
out = {'level': LEVEL, 'horizons': H, 'n_val': nv, 'n_test': len(Qt), 'delta': delta.round(5).tolist(), 'cov_raw': raw.round(4).tolist(),
       'cov_cal': cal.round(4).tolist(), 'width_raw': w_raw.round(5).tolist(), 'width_cal': w_cal.round(5).tolist(),
       'method': 'CQR conforme, scores max(q05-y, y-q95), offsets estimés sur la validation, évalués sur le test'}
p = ROOT / 'web/data/models.json'; m = json.loads(p.read_text()); m['calib'] = out; p.write_text(json.dumps(m, separators=(',', ':')))
print('couverture brute  ', raw.round(3).tolist()); print('couverture calibrée', cal.round(3).tolist()); print('largeur brute/cal (h=1,5,10)', [(round(w_raw[i], 4), round(w_cal[i], 4)) for i in (0, 4, 9)])
