"""Architectures fidèles (taille réduite) de TimeGrad et CSDI, en JAX (CPU).

TimeGrad (Rasul et al., 2021) : encodeur récurrent GRU sur le passé + réseau de bruit résiduel à convolutions dilatées
  (EpsilonTheta) conditionné par l'état caché ; génération autorégressive.
CSDI (Tashiro et al., 2021) : débruiteur à couches résiduelles avec transformeur d'attention temporelle puis
  d'attention entre séries, information annexe (temps, série, masque), activation à porte.
Ce sont des réimplémentations compactes (peu de canaux, peu de couches), entraînées ici : pas le code ni les poids des auteurs.
"""
import numpy as np, jax, jax.numpy as jnp
from jax import lax

T = 50
BETA = np.linspace(0.0001 ** 0.5, 0.5 ** 0.5, T) ** 2; ALPHA = 1 - BETA; AB = np.cumprod(ALPHA)
JAB = jnp.asarray(AB, jnp.float32); FREQ = 2.0 ** np.arange(8)
silu = jax.nn.silu
leaky = lambda x: jnp.where(x > 0, x, 0.4 * x)
gelu = lambda x: jax.nn.gelu(x, approximate=True)

def temb(t):
    tn = (t.astype(jnp.float32) / (T - 1))[:, None] * FREQ[None] * np.pi
    return jnp.concatenate([jnp.sin(tn), jnp.cos(tn)], -1)

def time_pe(L, d=16):
    pos = np.arange(L)[:, None]; i = np.arange(d // 2)[None]
    a = pos / (10000 ** (2 * i / d)); pe = np.zeros((L, d), np.float32); pe[:, 0::2] = np.sin(a); pe[:, 1::2] = np.cos(a); return pe

class Init:
    def __init__(s, key): s.key = key
    def n(s, *shape, sc=None):
        s.key, k = jax.random.split(s.key); sc = sc if sc is not None else 1 / np.sqrt(shape[0] if len(shape) < 3 else shape[0] * shape[1])
        return jax.random.normal(k, shape, jnp.float32) * sc
    def z(s, *shape): return jnp.zeros(shape, jnp.float32)
    def o(s, *shape): return jnp.ones(shape, jnp.float32)

# ---------------------------------------------------------------- TimeGrad
TG_CFG = dict(K=5, H=48, C=16, E=32, NL=4, dil=(1, 2, 1, 2), CU=16)
def tg_init(key, c=TG_CFG):
    I = Init(key); K, H, C, E, NL, CU = c['K'], c['H'], c['C'], c['E'], c['NL'], c['CU']
    p = {'gru_Wx': I.n(K, 3 * H), 'gru_Wh': I.n(H, 3 * H), 'gru_bx': I.z(3 * H), 'gru_bh': I.z(3 * H),
         'cu_W1': I.n(H, CU), 'cu_b1': I.z(CU), 'cu_W2': I.n(CU, K), 'cu_b2': I.z(K),
         'de_W1': I.n(16, E), 'de_b1': I.z(E), 'de_W2': I.n(E, E), 'de_b2': I.z(E), 'in_W': I.n(1, C, sc=1.0), 'in_b': I.z(C)}
    for i in range(NL):
        p.update({f'l{i}_dW': I.n(E, C), f'l{i}_db': I.z(C), f'l{i}_cW': I.n(1, 2 * C, sc=.5), f'l{i}_cb': I.z(2 * C),
                  f'l{i}_kW': I.n(3, C, 2 * C), f'l{i}_kb': I.z(2 * C), f'l{i}_oW': I.n(C, 2 * C), f'l{i}_ob': I.z(2 * C)})
    p.update({'sk_W': I.n(C, C), 'sk_b': I.z(C), 'out_W': I.n(C, 1, sc=.05), 'out_b': I.z(1)}); return p

def tg_encode(p, ctx):                       # (B,P,K) -> (B,H)
    H = p['gru_Wh'].shape[0]
    def step(h, x):
        gx = x @ p['gru_Wx'] + p['gru_bx']; gh = h @ p['gru_Wh'] + p['gru_bh']
        r = jax.nn.sigmoid(gx[:, :H] + gh[:, :H]); z = jax.nn.sigmoid(gx[:, H:2 * H] + gh[:, H:2 * H]); n = jnp.tanh(gx[:, 2 * H:] + r * gh[:, 2 * H:])
        return (1 - z) * n + z * h, None
    h, _ = lax.scan(step, jnp.zeros((ctx.shape[0], H), jnp.float32), ctx.transpose(1, 0, 2)); return h

def tg_eps(p, xt, h, t, c=TG_CFG):          # xt (B,K), h (B,H), t (B,) -> (B,K)
    K, C, NL = xt.shape[1], c['C'], c['NL']
    e = silu(silu(temb(t) @ p['de_W1'] + p['de_b1']) @ p['de_W2'] + p['de_b2'])
    cc = leaky(h @ p['cu_W1'] + p['cu_b1']); cc = leaky(cc @ p['cu_W2'] + p['cu_b2'])
    x = leaky(xt[..., None] @ p['in_W'] + p['in_b']); skip = 0
    for i in range(NL):
        d = c['dil'][i]; y = x + (e @ p[f'l{i}_dW'] + p[f'l{i}_db'])[:, None, :]
        cond = cc[..., None] @ p[f'l{i}_cW'] + p[f'l{i}_cb']
        yp = jnp.pad(y, ((0, 0), (d, d), (0, 0)))
        conv = sum(yp[:, j * d:j * d + K, :] @ p[f'l{i}_kW'][j] for j in range(3)) + p[f'l{i}_kb']
        y = conv + cond; y = jax.nn.sigmoid(y[..., :C]) * jnp.tanh(y[..., C:])
        y = y @ p[f'l{i}_oW'] + p[f'l{i}_ob']; x = (x + y[..., :C]) / np.sqrt(2); skip = skip + y[..., C:]
    x = leaky((skip / np.sqrt(NL)) @ p['sk_W'] + p['sk_b']); return (x @ p['out_W'] + p['out_b'])[..., 0]

# ---------------------------------------------------------------- CSDI
CS_CFG = dict(K=5, L=24, C=16, E=32, NL=2, NH=2, FF=32, FE=8)
def cs_init(key, c=CS_CFG):
    I = Init(key); K, C, E, NL, FF, FE = c['K'], c['C'], c['E'], c['NL'], c['FF'], c['FE']; S = 16 + FE + 1
    p = {'in_W': I.n(2, C, sc=.7), 'in_b': I.z(C), 'de_W1': I.n(16, E), 'de_b1': I.z(E), 'de_W2': I.n(E, E), 'de_b2': I.z(E), 'feat_emb': I.n(K, FE, sc=1.0)}
    for i in range(NL):
        p.update({f'l{i}_dW': I.n(E, C), f'l{i}_db': I.z(C), f'l{i}_mW': I.n(C, 2 * C), f'l{i}_mb': I.z(2 * C), f'l{i}_sW': I.n(S, 2 * C), f'l{i}_sb': I.z(2 * C), f'l{i}_oW': I.n(C, 2 * C), f'l{i}_ob': I.z(2 * C)})
        for a in ('t', 'f'):
            q = f'l{i}_{a}_'; p.update({q + 'qkv_W': I.n(C, 3 * C), q + 'qkv_b': I.z(3 * C), q + 'o_W': I.n(C, C), q + 'o_b': I.z(C), q + 'f1_W': I.n(C, FF), q + 'f1_b': I.z(FF), q + 'f2_W': I.n(FF, C), q + 'f2_b': I.z(C),
                                        q + 'n1g': I.o(C), q + 'n1b': I.z(C), q + 'n2g': I.o(C), q + 'n2b': I.z(C)})
    p.update({'o1_W': I.n(C, C), 'o1_b': I.z(C), 'o2_W': I.n(C, 1, sc=.05), 'o2_b': I.z(1)}); return p

def ln(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True); return (x - m) / jnp.sqrt(v + eps) * g + b
def mha(p, q, x, nh):
    N, S, C = x.shape; dh = C // nh; qkv = x @ p[q + 'qkv_W'] + p[q + 'qkv_b']; a, b, v = jnp.split(qkv, 3, -1)
    sp = lambda z: z.reshape(N, S, nh, dh).transpose(0, 2, 1, 3)
    att = jax.nn.softmax(sp(a) @ sp(b).transpose(0, 1, 3, 2) / np.sqrt(dh), -1); o = (att @ sp(v)).transpose(0, 2, 1, 3).reshape(N, S, C)
    return o @ p[q + 'o_W'] + p[q + 'o_b']
def trans(p, q, x, nh):
    x = ln(x + mha(p, q, x, nh), p[q + 'n1g'], p[q + 'n1b']); f = gelu(x @ p[q + 'f1_W'] + p[q + 'f1_b']) @ p[q + 'f2_W'] + p[q + 'f2_b']
    return ln(x + f, p[q + 'n2g'], p[q + 'n2b'])

def cs_eps(p, x0, xt, hide, t, c=CS_CFG):   # x0,xt,hide (B,L,K); t (B,) -> (B,L,K)
    B, L, K = x0.shape; C, NL, NH = c['C'], c['NL'], c['NH']; obs = 1 - hide
    h = jax.nn.relu(jnp.stack([x0 * obs, xt * hide], -1) @ p['in_W'] + p['in_b'])
    e = silu(silu(temb(t) @ p['de_W1'] + p['de_b1']) @ p['de_W2'] + p['de_b2'])
    pe = jnp.broadcast_to(jnp.asarray(time_pe(L))[None, :, None, :], (B, L, K, 16)); fe = jnp.broadcast_to(p['feat_emb'][None, None], (B, L, K, c['FE']))
    side = jnp.concatenate([pe, fe, obs[..., None]], -1); skip = 0
    for i in range(NL):
        y = h + (e @ p[f'l{i}_dW'] + p[f'l{i}_db'])[:, None, None, :]
        y = trans(p, f'l{i}_t_', y.transpose(0, 2, 1, 3).reshape(B * K, L, C), NH).reshape(B, K, L, C).transpose(0, 2, 1, 3)
        y = trans(p, f'l{i}_f_', y.reshape(B * L, K, C), NH).reshape(B, L, K, C)
        y = y @ p[f'l{i}_mW'] + p[f'l{i}_mb'] + side @ p[f'l{i}_sW'] + p[f'l{i}_sb']
        y = jax.nn.sigmoid(y[..., :C]) * jnp.tanh(y[..., C:]); y = y @ p[f'l{i}_oW'] + p[f'l{i}_ob']
        h = (h + y[..., :C]) / np.sqrt(2); skip = skip + y[..., C:]
    o = jax.nn.relu((skip / np.sqrt(NL)) @ p['o1_W'] + p['o1_b']); return (o @ p['o2_W'] + p['o2_b'])[..., 0]

# ---------------------------------------------------------------- optimiseur et utilitaires
def adam_init(p): return {'m': jax.tree_util.tree_map(jnp.zeros_like, p), 'v': jax.tree_util.tree_map(jnp.zeros_like, p), 't': jnp.zeros((), jnp.int32)}
def adam_step(p, g, s, lr, wd=0.0, clip=1.0):
    gn = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g))); sc = jnp.minimum(1.0, clip / (gn + 1e-9)); g = jax.tree_util.tree_map(lambda x: x * sc, g)
    t = s['t'] + 1; m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, s['m'], g); v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b ** 2, s['v'], g)
    p = jax.tree_util.tree_map(lambda w, a, b: w - lr * ((a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8) + wd * w), p, m, v)
    return p, {'m': m, 'v': v, 't': t}

def export_params(p):
    import base64
    return {k: {'shape': list(np.asarray(v).shape), 'data': base64.b64encode(np.asarray(v, '<f4').tobytes()).decode()} for k, v in p.items()}
def nparams(p): return int(sum(np.asarray(v).size for v in p.values()))

# ---------------------------------------------------------------- génération
@jax.jit
def _cs_eps_j(p, x0, xt, hide, t): return cs_eps(p, x0, xt, hide, t)
@jax.jit
def _tg_eps_j(p, xt, h, t): return tg_eps(p, xt, h, t)
_tg_enc_j = jax.jit(tg_encode)

def ddpm_loop(eps_fn, x, rng, hide=None, steps=None):
    """Boucle inverse standard (50 étapes). eps_fn(x, t_scalar_int) -> bruit prédit."""
    for t in reversed(range(T)):
        e = np.asarray(eps_fn(x, t)); mean = (x - BETA[t] / np.sqrt(1 - AB[t]) * e) / np.sqrt(ALPHA[t])
        if t > 0: mean = mean + np.sqrt((1 - AB[t - 1]) / (1 - AB[t]) * BETA[t]) * rng.standard_normal(x.shape).astype('f4')
        x = (mean * hide if hide is not None else mean).astype('f4')
    return x

def csdi_impute(p, win, hide, n, rng):
    """win (L,K) standardisé, hide (L,K) 0/1 -> (n,L,K) ; observé = valeur vraie."""
    x0 = np.tile(win[None], (n, 1, 1)).astype('f4'); hd = np.tile(hide[None].astype('f4'), (n, 1, 1))
    x = (rng.standard_normal(x0.shape).astype('f4') * hd)
    out = ddpm_loop(lambda x_, t: _cs_eps_j(p, x0, x_, hd, np.full(n, t)), x, rng, hd)
    return out * hd + x0 * (1 - hd)

def tg_forecast(p, ctx, H, n, rng):
    """ctx (P,K) standardisé -> (n,H,K) trajectoires conjointes, autorégressif."""
    P, K = ctx.shape; hist = np.tile(ctx[None], (n, 1, 1)).astype('f4'); outs = []
    for _ in range(H):
        h = _tg_enc_j(p, hist[:, -P:]); x = rng.standard_normal((n, K)).astype('f4')
        y = ddpm_loop(lambda x_, t: _tg_eps_j(p, x_, h, np.full(n, t)), x, rng); outs.append(y); hist = np.concatenate([hist, y[:, None]], 1)
    return np.stack(outs, 1)
