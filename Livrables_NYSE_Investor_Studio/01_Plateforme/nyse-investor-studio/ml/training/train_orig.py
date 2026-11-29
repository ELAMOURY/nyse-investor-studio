"""Entraîne TimeGrad (GRU) et CSDI (attention) en JAX avec les mêmes données/découpage que les variantes MLP.
Usage : python ml/training/train_orig.py csdi 8000   |   python ml/training/train_orig.py tg 5000"""
import sys, pickle, time, pathlib, numpy as np, pandas as pd, jax, jax.numpy as jnp
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from ml.training.jax_models import *
from ml.training.diffusion_np import train_mask
SEED = 2026; T5 = ['AAPL', 'MSFT', 'AMZN', 'JPM', 'XOM']; L, P = 24, 20

def load():
    df = pd.read_csv(ROOT / 'data/raw/prices-split-adjusted.csv'); df = df[df.symbol.isin(T5)]
    C = df.pivot(index='date', columns='symbol', values='close')[T5].values; R = np.diff(np.log(C), axis=0); n = len(R)
    i_tr, i_va = int(.6 * n), int(.8 * n); mu, sd = R[:i_tr].mean(0), R[:i_tr].std(0); Z = np.clip((R - mu) / sd, -6, 6)
    return R, Z, mu, sd, i_tr, i_va

def train_csdi(steps):
    R, Z, mu, sd, i_tr, i_va = load(); rng = np.random.default_rng(SEED)
    wins = lambda A: np.stack([A[i:i + L] for i in range(len(A) - L + 1)]).astype('f4')
    Wtr, Wva = wins(Z[:i_tr]), wins(Z[i_tr:i_va]); pool = train_mask(12000, L, 5, rng).reshape(-1, L, 5).astype('f4')
    p = cs_init(jax.random.PRNGKey(SEED)); s = adam_init(p)
    def loss(p, x0, hide, t, eps):
        xt = jnp.sqrt(JAB[t])[:, None, None] * x0 + jnp.sqrt(1 - JAB[t])[:, None, None] * eps
        return (((cs_eps(p, x0, xt, hide, t) - eps) * hide) ** 2).sum() / jnp.maximum(hide.sum(), 1)
    @jax.jit
    def upd(p, s, x0, hide, t, eps, lr):
        l, g = jax.value_and_grad(loss)(p, x0, hide, t, eps); p, s = adam_step(p, g, s, lr, wd=1e-4); return p, s, l
    vl = jax.jit(loss); vr = np.random.default_rng(123); vh = pool[vr.integers(0, len(pool), len(Wva))]; vt = vr.integers(0, T, len(Wva)); ve = vr.standard_normal(Wva.shape).astype('f4')
    best = (1e9, None); log = []; t0 = time.time()
    for it in range(1, steps + 1):
        idx = rng.integers(0, len(Wtr), 32); hide = pool[rng.integers(0, len(pool), 32)]; t = rng.integers(0, T, 32); eps = rng.standard_normal((32, L, 5)).astype('f4')
        lr = 1e-3 * 0.5 * (1 + np.cos(np.pi * it / steps)) + 5e-5; p, s, l = upd(p, s, Wtr[idx], hide, t, eps, lr)
        if it % 250 == 0:
            v = float(vl(p, Wva, vh, vt, ve)); log.append({'step': it, 'val_loss': v, 'train_loss': float(l)})
            if v < best[0]: best = (v, jax.tree_util.tree_map(np.asarray, p))
            print('csdi', it, round(v, 4), round(time.time() - t0), 's', flush=True)
    return best[1], log

def train_tg(steps):
    R, Z, mu, sd, i_tr, i_va = load(); rng = np.random.default_rng(SEED + 1)
    mk = lambda A: (np.stack([A[i - P:i] for i in range(P, len(A))]).astype('f4'), A[P:].astype('f4'))
    Ctr, Ytr = mk(Z[:i_tr]); Cva, Yva = mk(Z[i_tr - P:i_va]); p = tg_init(jax.random.PRNGKey(SEED + 1)); s = adam_init(p)
    def loss(p, ctx, y, t, eps):
        xt = jnp.sqrt(JAB[t])[:, None] * y + jnp.sqrt(1 - JAB[t])[:, None] * eps; return ((tg_eps(p, xt, tg_encode(p, ctx), t) - eps) ** 2).mean()
    @jax.jit
    def upd(p, s, ctx, y, t, eps, lr):
        l, g = jax.value_and_grad(loss)(p, ctx, y, t, eps); p, s = adam_step(p, g, s, lr, wd=2e-2); return p, s, l
    vl = jax.jit(loss); vr = np.random.default_rng(321); vt = vr.integers(0, T, len(Yva)); ve = vr.standard_normal(Yva.shape).astype('f4')
    best = (1e9, None); log = []; t0 = time.time()
    for it in range(1, steps + 1):
        idx = rng.integers(0, len(Ctr), 256); t = rng.integers(0, T, 256); eps = rng.standard_normal((256, 5)).astype('f4'); ctx = Ctr[idx] + 0.3 * rng.standard_normal(Ctr[idx].shape).astype('f4')
        lr = 1e-3 * 0.5 * (1 + np.cos(np.pi * it / steps)) + 5e-5; p, s, l = upd(p, s, ctx, Ytr[idx], t, eps, lr)
        if it % 100 == 0:
            v = float(vl(p, Cva, Yva, vt, ve)); log.append({'step': it, 'val_loss': v, 'train_loss': float(l)})
            if v < best[0]: best = (v, jax.tree_util.tree_map(np.asarray, p), it)
            if it % 500 == 0: print('tg', it, round(v, 4), 'best', round(best[0], 4), '@', best[2], round(time.time() - t0), 's', flush=True)
    return best[1], log, best[2]

if __name__ == '__main__':
    which, steps = sys.argv[1], int(sys.argv[2]); out = ROOT / f'data/checkpoints/orig_{which}.pkl'
    if which == 'csdi': p, log = train_csdi(steps); pickle.dump({'p': p, 'log': log, 'steps': steps, 'cfg': CS_CFG}, open(out, 'wb'))
    else: p, log, b = train_tg(steps); pickle.dump({'p': p, 'log': log, 'steps': steps, 'best_step': b, 'cfg': TG_CFG}, open(out, 'wb'))
    print('SAVED', out)
