"""Évalue TimeGrad (GRU) et CSDI (attention) : benchmark d'imputation, prévision, calibration conforme, vecteurs de test.
Usage : python ml/training/eval_orig.py imp|fc|calib|vectors|merge"""
import sys, json, math, pickle, pathlib, numpy as np, jax, jax.numpy as jnp
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from ml.training.jax_models import *
from ml.training.train_orig import load, L, P, T5
from ml.baselines.imputation import make_mask
from ml.evaluation.crps import crps_samples, train_scale
CK = ROOT / 'data/checkpoints'; ld = lambda n: pickle.load(open(CK / f'orig_{n}.pkl', 'rb'))
J = lambda p: jax.tree_util.tree_map(jnp.asarray, p)

def stage_imp(only=None):
    R, Z, mu, sd, i_tr, i_va = load(); pc = J(ld('csdi')['p']); test = R[i_va:]; test = test[: (len(test) // L) * L]; scale = train_scale(R[:i_tr]); NS = 50; rows = []
    for kind in ([only] if only else ['random', 'block']):
        for rate in [0.1, 0.2, 0.3, 0.5]:
            for seed in range(5):
                mt = make_mask(test.shape, rate, kind, seed); rg = np.random.default_rng(seed * 100 + int(rate * 10) + 7); cs = np.zeros((NS,) + test.shape)
                for w in range(len(test) // L):
                    sl = slice(w * L, (w + 1) * L); hide = mt[sl]
                    if hide.any(): cs[:, sl] = csdi_impute(pc, np.clip((test[sl] - mu) / sd, -6, 6).astype('f4'), hide, NS, rg) * sd + mu
                    else: cs[:, sl] = test[sl]
                c = crps_samples(cs, test)
                for j, tk in enumerate(T5 + ['ALL']):
                    cc = c[:, j][mt[:, j]] if tk != 'ALL' else c[mt]; rows.append(['csdi', kind, rate, seed, tk, float(cc.mean()), float(cc.mean() / scale)])
        print('imp', kind, flush=True)
    json.dump(rows, open(CK / f'orig_imp_rows_{only or "all"}.json', 'w'))
    import collections; d = collections.defaultdict(list)
    for r in rows:
        if r[4] == 'ALL': d[(r[1], r[2])].append(r[6])
    for k, v in sorted(d.items()): print(k, round(np.mean(v), 3))

def ewma_pass(): pass

def stage_fc():
    R, Z, mu, sd, i_tr, i_va = load(); pt = J(ld('tg')['p']); n = len(R); trn = R[:i_tr]; NF = 100; rf = np.random.default_rng(99)
    scale1 = np.abs(trn).mean(); cs5 = np.array([trn[i:i + 5].sum(0) for i in range(len(trn) - 4)]); scale5 = np.abs(cs5).mean(); c1, c5, cov = [], [], []
    for t in range(i_va, n - 5, 2):
        s = tg_forecast(pt, Z[t - P:t].astype('f4'), 5, NF, rf) * sd + mu; y1, y5 = R[t], R[t:t + 5].sum(0)
        c1.append(crps_samples(s[:, 0], y1) / scale1); c5.append(crps_samples(s.sum(1), y5) / scale5); lo, hi = np.quantile(s[:, 0], [.05, .95], 0); cov.append(((y1 >= lo) & (y1 <= hi)).mean())
    se = lambda v: float(np.std(np.mean(v, 1)) / np.sqrt(len(v))); out = {'1d': {'ncrps': float(np.mean(c1)), 'se': se(c1)}, '5d': {'ncrps': float(np.mean(c5)), 'se': se(c5)}, 'cov90': float(np.mean(cov)), 'n_origins': len(c1)}
    json.dump(out, open(CK / 'orig_fc.json', 'w')); print(out)

def stage_calib():
    R, Z, mu, sd, i_tr, i_va = load(); pt = J(ld('tg')['p']); n = len(R); H, NF, LEVEL = 10, 100, 0.9
    def collect(origins, seed):
        rg = np.random.default_rng(seed); Q, Y = [], []
        for t in origins:
            cum = np.cumsum(tg_forecast(pt, Z[t - P:t].astype('f4'), H, NF, rg) * sd + mu, 1); Q.append(np.quantile(cum, [.05, .95], 0)); Y.append(np.cumsum(R[t:t + H], 0))
        return np.array(Q), np.array(Y)
    Qv, Yv = collect(range(i_tr + P, i_va - H, 2), 1); sc = np.maximum(Qv[:, 0] - Yv, Yv - Qv[:, 1]); nv = len(sc); k = min(nv, math.ceil((nv + 1) * LEVEL)); delta = np.sort(sc, 0)[k - 1]
    Qt, Yt = collect(range(i_va, n - H, 2), 2); raw = ((Yt >= Qt[:, 0]) & (Yt <= Qt[:, 1])).mean((0, 2)); cal = ((Yt >= Qt[:, 0] - delta) & (Yt <= Qt[:, 1] + delta)).mean((0, 2))
    w_raw = (Qt[:, 1] - Qt[:, 0]).mean((0, 2)); w_cal = w_raw + 2 * delta.mean(1)
    out = {'level': LEVEL, 'horizons': H, 'n_val': nv, 'n_test': len(Qt), 'delta': delta.round(5).tolist(), 'cov_raw': raw.round(4).tolist(), 'cov_cal': cal.round(4).tolist(), 'width_raw': w_raw.round(5).tolist(), 'width_cal': w_cal.round(5).tolist(),
           'method': 'CQR conforme, scores max(q05-y, y-q95), offsets estimés sur la validation, évalués sur le test'}
    json.dump(out, open(CK / 'orig_calib.json', 'w')); print('brute', raw.round(3).tolist()); print('calibrée', cal.round(3).tolist())

def stage_vectors():
    pt, pc = J(ld('tg')['p']), J(ld('csdi')['p']); r = np.random.default_rng(5); B = 3
    ctx = r.standard_normal((B, P, 5)).astype('f4'); xt = r.standard_normal((B, 5)).astype('f4'); t = np.array([0, 17, 49])
    h = tg_encode(pt, ctx); e = tg_eps(pt, xt, h, t)
    x0 = r.standard_normal((B, L, 5)).astype('f4'); xn = r.standard_normal((B, L, 5)).astype('f4'); hide = (r.random((B, L, 5)) < .4).astype('f4'); ec = cs_eps(pc, x0, xn, hide, t)
    f = lambda a: np.asarray(a, 'f4').ravel().tolist()
    json.dump({'t': t.tolist(), 'tg': {'ctx': f(ctx), 'xt': f(xt), 'h': f(h), 'eps': f(e)}, 'csdi': {'x0': f(x0), 'xt': f(xn), 'hide': f(hide), 'eps': f(ec)}}, open(ROOT / 'web/tests/vectors_orig.json', 'w'))
    print('vecteurs OK', float(np.abs(np.asarray(e)).mean()), float(np.abs(np.asarray(ec)).mean()))

def stage_merge():
    mp = ROOT / 'web/data/models.json'; m = json.loads(mp.read_text()); tg, cs = ld('tg'), ld('csdi'); fc = json.load(open(CK / 'orig_fc.json')); base = m['fc']
    ofc = {'1d': {'timegrad_lite': fc['1d'], 'bootstrap': base['1d']['bootstrap'], 'ewma_gaussian': base['1d']['ewma_gaussian']}, '5d': {'timegrad_lite': fc['5d'], 'bootstrap': base['5d']['bootstrap'], 'ewma_gaussian': base['5d']['ewma_gaussian']},
           'coverage90_1d': {'timegrad_lite': fc['cov90'], 'bootstrap': base['coverage90_1d']['bootstrap'], 'ewma_gaussian': base['coverage90_1d']['ewma_gaussian']}, 'n_origins': fc['n_origins']}
    rows = [r for r in m['imp_rows'] if r[0] != 'csdi'] + json.load(open(CK / 'orig_imp_rows_random.json')) + json.load(open(CK / 'orig_imp_rows_block.json'))
    m['orig'] = {'csdi': {'kind': 'attn', 'cfg': CS_CFG, 'params': export_params(cs['p']), 'n_params': nparams(cs['p'])}, 'tg': {'kind': 'gru', 'cfg': {**TG_CFG, 'dil': list(TG_CFG['dil'])}, 'params': export_params(tg['p']), 'n_params': nparams(tg['p'])},
                 'imp_rows': rows, 'fc': ofc, 'calib': json.load(open(CK / 'orig_calib.json')), 'logs': {'csdi': cs['log'], 'tg': tg['log']}, 'steps': {'csdi': cs['steps'], 'tg': tg['steps'], 'tg_best': tg['best_step']}, 'imp_n': 50}
    mp.write_text(json.dumps(m, separators=(',', ':'))); print('models.json mis à jour,', round(mp.stat().st_size / 1e6, 2), 'Mo')

if __name__ == '__main__': globals()['stage_' + sys.argv[1]](*sys.argv[2:])
