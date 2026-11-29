"""Compact diffusion models in pure NumPy (no PyTorch available here).
 - CSDI-lite : conditional score-based diffusion imputer; MLP denoiser on a (L x K) window.
 - TimeGrad-lite : autoregressive conditional diffusion forecaster; the RNN encoder of TimeGrad is replaced
   by an MLP over the last P days (documented simplification).
Both are SIMPLIFIED variants, not the architectures of the original papers."""
import numpy as np, time

T_DIFF = 50
BETA = np.linspace(0.0001**0.5, 0.5**0.5, T_DIFF)**2          # CSDI quadratic schedule
ALPHA = 1 - BETA; AB = np.cumprod(ALPHA)
FREQ = 2.0 ** np.arange(8)

def temb(t):  # t int array -> (n,16)
    tn = (np.asarray(t, float) / (T_DIFF - 1))[:, None] * FREQ[None] * np.pi
    return np.concatenate([np.sin(tn), np.cos(tn)], 1).astype('f4')

class MLP:
    def __init__(s, sizes, rng):
        s.W = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype('f4') for a, b in zip(sizes[:-1], sizes[1:])]
        s.W[-1] *= 0.1
        s.b = [np.zeros(b, 'f4') for b in sizes[1:]]
        s.m = [np.zeros_like(p) for p in s.W + s.b]; s.v = [np.zeros_like(p) for p in s.W + s.b]; s.t = 0
    def fwd(s, x):
        s.xs = [x]; s.ms = []; h = x; L = len(s.W)
        for i in range(L):
            z = h @ s.W[i] + s.b[i]
            if i < L - 1:
                m = z > 0; h = z * m; s.ms.append(m)
            else: h = z
            s.xs.append(h)
        return h
    def bwd(s, g):
        L = len(s.W); gW = [None] * L; gb = [None] * L
        for i in reversed(range(L)):
            gW[i] = s.xs[i].T @ g; gb[i] = g.sum(0)
            if i > 0: g = (g @ s.W[i].T) * s.ms[i - 1]
        return gW + gb
    def step(s, grads, lr, wd=1e-5):
        s.t += 1; ps = s.W + s.b
        for k, (p, g) in enumerate(zip(ps, grads)):
            s.m[k] = 0.9 * s.m[k] + 0.1 * g; s.v[k] = 0.999 * s.v[k] + 0.001 * g * g
            mh = s.m[k] / (1 - 0.9 ** s.t); vh = s.v[k] / (1 - 0.999 ** s.t)
            p -= (lr * mh / (np.sqrt(vh) + 1e-8) + lr * wd * p).astype('f4')
    def state(s): return [p.copy() for p in s.W + s.b]
    def load(s, st):
        L = len(s.W)
        for i, p in enumerate(st): (s.W + s.b)[i][...] = p

def ddpm_sample(net, cond_fn, shape, rng, hide=None):
    """Generic reverse process. cond_fn(x,t)-> network input. hide: mask of entries being generated."""
    x = rng.standard_normal(shape).astype('f4')
    if hide is not None: x = x * hide
    for t in reversed(range(T_DIFF)):
        eps = net.fwd(cond_fn(x, np.full(shape[0], t)))
        mean = (x - BETA[t] / np.sqrt(1 - AB[t]) * eps) / np.sqrt(ALPHA[t])
        if t > 0:
            sig = np.sqrt((1 - AB[t - 1]) / (1 - AB[t]) * BETA[t]); mean = mean + sig * rng.standard_normal(shape).astype('f4')
        x = mean * hide if hide is not None else mean
    return x

# ---------------- CSDI-lite ----------------
def csdi_input(xt, x0, hide, t):
    obs = 1 - hide
    return np.concatenate([xt * hide, x0 * obs, obs, temb(t)], 1).astype('f4')

def train_mask(B, L, K, rng):
    h = np.zeros((B, L, K), 'f4')
    for i in range(B):
        r = rng.uniform(0.1, 0.7)
        if rng.random() < 0.5: h[i] = rng.random((L, K)) < r
        else:
            while h[i].mean() < r:
                c, t0 = rng.integers(K), rng.integers(0, L - 2); h[i, t0:t0 + rng.integers(2, 7), c] = 1
    return h.reshape(B, -1)

def csdi_impute(net, xwin, hide, n, rng):
    """xwin (L,K) standardized, hide (L,K) bool -> samples (n,L,K) (observed entries = truth)."""
    D = xwin.size; x0 = np.tile(xwin.reshape(1, -1), (n, 1)).astype('f4'); h = np.tile(hide.reshape(1, -1).astype('f4'), (n, 1))
    out = ddpm_sample(net, lambda x, t: csdi_input(x, x0, h, t), (n, D), rng, h)
    return (out * h + x0 * (1 - h)).reshape(n, *xwin.shape)

def train_csdi(Ztr, Zva, L, steps, rng, log):
    K = Ztr.shape[1]; D = L * K
    wins = lambda Z: np.stack([Z[i:i + L] for i in range(len(Z) - L + 1)]).astype('f4')
    Wtr, Wva = wins(Ztr), wins(Zva)
    net = MLP([3 * D + 16, 192, 192, D], rng); best = (1e9, None); t0 = time.time()
    vr = np.random.default_rng(123); vh = train_mask(len(Wva), L, K, vr); vt = vr.integers(0, T_DIFF, len(Wva)); ve = vr.standard_normal(Wva.reshape(len(Wva), -1).shape).astype('f4')
    for it in range(1, steps + 1):
        B = 128; idx = rng.integers(0, len(Wtr), B); x0 = Wtr[idx].reshape(B, -1); h = train_mask(B, L, K, rng)
        t = rng.integers(0, T_DIFF, B); e = rng.standard_normal(x0.shape).astype('f4')
        xt = np.sqrt(AB[t])[:, None] * x0 + np.sqrt(1 - AB[t])[:, None] * e
        out = net.fwd(csdi_input(xt, x0, h, t)); g = 2 * (out - e) * h / max(h.sum(), 1)
        net.step(net.bwd(g.astype('f4')), 1e-3 * (0.5 * (1 + np.cos(np.pi * it / steps))) + 5e-5)
        if it % 500 == 0:
            x0v = Wva.reshape(len(Wva), -1); xtv = np.sqrt(AB[vt])[:, None] * x0v + np.sqrt(1 - AB[vt])[:, None] * ve
            vl = float((((net.fwd(csdi_input(xtv, x0v, vh, vt)) - ve) ** 2) * vh).sum() / vh.sum())
            log.append({'step': it, 'val_loss': vl, 'train_loss': float(((out - e) ** 2 * h).sum() / h.sum())})
            print('csdi', it, round(vl, 4), round(time.time() - t0), 's', flush=True)
            if vl < best[0]: best = (vl, net.state())
    net.load(best[1]); return net

# ---------------- TimeGrad-lite ----------------
def tg_input(xt, ctx, t): return np.concatenate([xt, ctx, temb(t)], 1).astype('f4')

def train_tg(Ztr, Zva, P, steps, rng, log):
    K = Ztr.shape[1]
    mk = lambda Z: (np.stack([Z[i - P:i].reshape(-1) for i in range(P, len(Z))]).astype('f4'), Z[P:].astype('f4'))
    Ctr, Ytr = mk(Ztr); Cva, Yva = mk(Zva)
    net = MLP([K + P * K + 16, 96, 96, K], rng); best = (1e9, None); t0 = time.time()
    vr = np.random.default_rng(321); vt = vr.integers(0, T_DIFF, len(Yva)); ve = vr.standard_normal(Yva.shape).astype('f4')
    for it in range(1, steps + 1):
        B = 256; idx = rng.integers(0, len(Ctr), B); y = Ytr[idx]; c = Ctr[idx] + 0.3 * rng.standard_normal((B, Ctr.shape[1])).astype('f4')
        t = rng.integers(0, T_DIFF, B); e = rng.standard_normal(y.shape).astype('f4')
        xt = np.sqrt(AB[t])[:, None] * y + np.sqrt(1 - AB[t])[:, None] * e
        out = net.fwd(tg_input(xt, c, t)); g = 2 * (out - e) / out.size
        net.step(net.bwd(g.astype('f4')), 4e-4 * (0.5 * (1 + np.cos(np.pi * it / steps))) + 2e-5, wd=2e-2)
        if it % 100 == 0:
            xtv = np.sqrt(AB[vt])[:, None] * Yva + np.sqrt(1 - AB[vt])[:, None] * ve
            vl = float(((net.fwd(tg_input(xtv, Cva, vt)) - ve) ** 2).mean())
            log.append({'step': it, 'val_loss': vl, 'train_loss': float(((out - e) ** 2).mean())})
            print('tg', it, round(vl, 4), round(time.time() - t0), 's', flush=True)
            if vl < best[0]: best = (vl, net.state())
    net.load(best[1]); return net

def tg_forecast(net, ctx_z, H, n, rng):
    """ctx_z (P,K) standardized past; returns (n,H,K) standardized joint scenarios (autoregressive)."""
    P, K = ctx_z.shape; hist = np.tile(ctx_z[None], (n, 1, 1)); outs = []
    for _ in range(H):
        c = hist[:, -P:].reshape(n, -1)
        y = ddpm_sample(net, lambda x, t: tg_input(x, c, t), (n, K), rng)
        outs.append(y); hist = np.concatenate([hist, y[:, None]], 1)
    return np.stack(outs, 1)
