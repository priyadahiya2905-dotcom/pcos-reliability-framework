"""RASG-Net: Reliability-Aware Source-Gated Network (JAX implementation).

Per source s: encoder E_s([values, mask]) -> h_s, source head p_s.
Reliability signals r_s = [availability a_s, plausibility q_s, density d_s,
source uncertainty u_s (entropy of p_s, stop-gradient)].
Gate g([h_s, r_s]) -> masked softmax weights w_s; z = sum_s w_s h_s; p = sigma(f(z)).
Loss = BCE(p) + lambda * sum_s m_s BCE(p_s) - beta * H(w).
Training uses source dropout and cell dropout so the gate learns real gaps.
"""
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
import optax
from common import SRC_IDX, NSRC, MAXF, IS_BIN

jax.config.update("jax_enable_x64", False)
H, G = 32, 16

# gather index [S, MAXF] into feature axis, with padding mask
_GIDX = np.zeros((NSRC, MAXF), np.int32)
_GMSK = np.zeros((NSRC, MAXF), np.float32)
for s, idx in enumerate(SRC_IDX):
    _GIDX[s, :len(idx)] = idx
    _GMSK[s, :len(idx)] = 1
GIDX, GMSK = jnp.array(_GIDX), jnp.array(_GMSK)
CONT = jnp.array((~IS_BIN).astype(np.float32))[GIDX] * GMSK   # continuous-feature mask [S,F]
NSIG = 5

DEFAULT = dict(gate=True, signals=(1, 1, 1, 1, 1), fusion="evidence", depth=1, src_dropout=0.3, cell_dropout=0.3, corrupt=0.5,
               lam=0.5, beta=0.01, epochs=150, lr=3e-3, wd=1e-2)


def init(key):
    ks = jax.random.split(key, 8)
    gl = lambda k, shape, fan: jax.random.normal(k, shape) * jnp.sqrt(2.0 / fan)
    return dict(
        W1=gl(ks[0], (NSRC, 2 * MAXF, H), 2 * MAXF), b1=jnp.zeros((NSRC, H)),
        W2=gl(ks[1], (NSRC, H, H), H), b2=jnp.zeros((NSRC, H)),
        Wsh=gl(ks[2], (NSRC, H), H) * 0.5, bsh=jnp.zeros((NSRC,)),
        Wg1=gl(ks[3], (H + NSIG, G), H + NSIG), bg1=jnp.zeros((G,)),
        Wg2=gl(ks[4], (G,), G), bg_src=jnp.zeros((NSRC,)),
        Wf1=gl(ks[5], (H, G), H), bf1=jnp.zeros((G,)),
        Wf2=gl(ks[6], (G,), G), bf2=jnp.zeros(()),
        We=gl(ks[7], (NSRC, H), H) * 0.5,
    )


def forward(params, V, M, R, cfg_gate=True, signals=(1, 1, 1, 1, 1), fusion="evidence", depth=1):
    """Returns logit [N], source logits [N,S], weights [N,S], source mask [N,S]."""
    Vs = V[:, GIDX] * GMSK            # [N,S,F]
    Ms = M[:, GIDX] * GMSK
    x = jnp.concatenate([Vs * Ms, Ms], -1)           # [N,S,2F]
    h = jax.nn.relu(jnp.einsum("nsf,sfh->nsh", x, params["W1"]) + params["b1"])
    if depth == 2:
        h = jax.nn.relu(jnp.einsum("nsh,shk->nsk", h, params["W2"]) + params["b2"])
    src_logit = jnp.einsum("nsh,sh->ns", h, params["Wsh"]) + params["bsh"]
    m = (Ms.sum(-1) > 0).astype(jnp.float32)          # source present at all
    ps = jax.nn.sigmoid(jax.lax.stop_gradient(src_logit))
    u = -(ps * jnp.log(ps + 1e-7) + (1 - ps) * jnp.log(1 - ps + 1e-7))
    # cross-source consistency: disagreement of a source with the other present sources
    n_oth = m.sum(-1, keepdims=True) - m
    oth = ((ps * m).sum(-1, keepdims=True) - ps * m) / jnp.maximum(n_oth, 1)
    cons = jnp.where(n_oth > 0, jnp.abs(ps - oth), 0.0) * m
    sig = jnp.concatenate([R, u[..., None], cons[..., None]], -1) * jnp.array(signals, jnp.float32)
    if cfg_gate:
        g = jnp.tanh(jnp.concatenate([h, sig], -1) @ params["Wg1"] + params["bg1"])
        score = g @ params["Wg2"] + params["bg_src"]
    else:
        score = jnp.zeros_like(m)
    score = jnp.where(m > 0, score, -1e9)
    w = jax.nn.softmax(score, -1) * m
    w = w / jnp.maximum(w.sum(-1, keepdims=True), 1e-9)
    if fusion == "evidence":
        # reliability-weighted evidence fusion: each source contributes a signed
        # evidence score e_s; the gate rescales it (weights average 1 over present sources)
        e = jnp.einsum("nsh,sh->ns", h, params["We"])
        contrib = w * m.sum(-1, keepdims=True) * e
        logit = contrib.sum(-1) + params["bf2"]
    else:
        z = jnp.einsum("ns,nsh->nh", w, h)
        f = jax.nn.relu(z @ params["Wf1"] + params["bf1"])
        logit = f @ params["Wf2"] + params["bf2"]
        contrib = None
    return logit, src_logit, w, m


def _bce(logit, y, pw):
    return -(pw * y * jax.nn.log_sigmoid(logit) + (1 - y) * jax.nn.log_sigmoid(-logit))


@partial(jax.jit, static_argnames=("gate", "signals", "fusion", "depth", "epochs", "src_dropout", "corrupt",
                                   "cell_dropout", "lam", "beta", "lr", "wd"))
def train(key, V, M, R, y, sw, pw, gate=True, signals=(1, 1, 1, 1, 1), fusion="evidence", depth=1, epochs=300,
          src_dropout=0.3, cell_dropout=0.3, corrupt=0.3, lam=0.5, beta=0.01, lr=3e-3, wd=1e-4):
    k0, key = jax.random.split(key)
    params = init(k0)
    opt = optax.adamw(lr, weight_decay=wd)
    state = opt.init(params)
    fmask_of_src = jnp.zeros((NSRC, V.shape[1])).at[
        jnp.repeat(jnp.arange(NSRC), MAXF), GIDX.reshape(-1)].max(GMSK.reshape(-1))
    CONTF = jnp.array((~IS_BIN).astype(np.float32))

    def loss_fn(p, Vd, Md, Rd):
        logit, sl, w, m = forward(p, Vd, Md, Rd, gate, signals, fusion, depth)
        l = _bce(logit, y, pw)
        ls = (_bce(sl, y[:, None], pw) * m).sum(-1)
        ent = -(w * jnp.log(w + 1e-9)).sum(-1)
        return ((l + lam * ls - beta * ent) * sw).sum() / sw.sum()

    def step(carry, k):
        p, st = carry
        k1, k2, k3, k4, k5, k6 = jax.random.split(k, 6)
        keep_src = (jax.random.uniform(k1, (V.shape[0], NSRC)) > src_dropout).astype(jnp.float32)
        # never drop every source
        keep_src = jnp.where(keep_src.sum(-1, keepdims=True) == 0, 1.0, keep_src)
        fkeep = keep_src @ fmask_of_src
        ckeep = (jax.random.uniform(k2, M.shape) > cell_dropout).astype(jnp.float32)
        Md = M * fkeep * ckeep
        # recompute availability signal for dropped cells (plausibility, density kept)
        avail = (Md[:, GIDX] * GMSK).sum(-1) / GMSK.sum(-1)
        Rd = R.at[..., 0].set(avail)
        Rd = Rd.at[..., 1].multiply((avail > 0).astype(jnp.float32))
        Rd = Rd.at[..., 2].multiply((avail > 0).astype(jnp.float32))
        # source-corruption augmentation: one random source gets Gaussian noise of random size,
        # so the gate learns to distrust sources whose values are unreliable
        hit = jax.random.uniform(k3, (V.shape[0],)) < corrupt
        which = jax.random.randint(k4, (V.shape[0],), 0, NSRC)
        sd = jax.random.uniform(k5, (V.shape[0],), minval=0.5, maxval=2.5)
        fsel = fmask_of_src[which] * (hit * sd)[:, None] * CONTF
        Vd = V + jax.random.normal(k6, V.shape) * fsel
        # binary features of the corrupted source are flipped with probability 0.3
        k7 = jax.random.fold_in(k6, 1)
        bsel = fmask_of_src[which] * hit[:, None] * (1 - CONTF)
        flip = (jax.random.uniform(k7, V.shape) < 0.3) * bsel
        Vd = jnp.where(flip > 0, 1.0 - Vd, Vd)
        z2 = jnp.minimum(Vd[:, GIDX] ** 2, 25.0) * (Md[:, GIDX] * CONT)
        ncont = (Md[:, GIDX] * CONT).sum(-1)
        dens = jnp.log1p(jnp.where(ncont > 0, z2.sum(-1) / jnp.maximum(ncont, 1), 0.0))
        Rd = Rd.at[..., 2].set(dens)
        l, gr = jax.value_and_grad(loss_fn)(p, Vd, Md, Rd)
        upd, st = opt.update(gr, st, p)
        return (optax.apply_updates(p, upd), st), l

    (params, _), losses = jax.lax.scan(step, (params, state), jax.random.split(key, epochs))
    return params, losses


@partial(jax.jit, static_argnames=("gate", "signals", "fusion", "depth"))
def predict(params, V, M, R, gate=True, signals=(1, 1, 1, 1, 1), fusion="evidence", depth=1):
    return forward(params, V, M, R, gate, signals, fusion, depth)


def fit_ensemble(seed, V, M, R, y, n_members=5, pad_to=None, **cfg):
    c = {**DEFAULT, **cfg}
    n = len(y)
    pad = (pad_to or n) - n
    Vp = np.pad(V, ((0, pad), (0, 0)))
    Mp = np.pad(M, ((0, pad), (0, 0)))
    Rp = np.pad(R, ((0, pad), (0, 0), (0, 0)))
    yp = np.pad(y.astype(np.float32), (0, pad))
    sw = np.pad(np.ones(n, np.float32), (0, pad))
    pw = float((y == 0).sum() / max((y == 1).sum(), 1))
    members = []
    for i in range(n_members):
        p, _ = train(jax.random.PRNGKey(seed * 100 + i), Vp, Mp, Rp, yp, sw, pw,
                     gate=c["gate"], signals=tuple(c["signals"]), fusion=c["fusion"], depth=c["depth"], epochs=c["epochs"],
                     src_dropout=c["src_dropout"], cell_dropout=c["cell_dropout"], corrupt=c["corrupt"],
                     lam=c["lam"], beta=c["beta"], lr=c["lr"], wd=c["wd"])
        jax.block_until_ready(p)
        members.append(p)
    return members, c


def predict_ensemble(members, c, V, M, R):
    outs = [predict(p, V, M, R, c["gate"], tuple(c["signals"]), c["fusion"], c["depth"]) for p in members]
    logit = np.stack([np.asarray(o[0]) for o in outs])          # [E,N]
    slog = np.stack([np.asarray(o[1]) for o in outs])           # [E,N,S]
    w = np.stack([np.asarray(o[2]) for o in outs])
    m = np.asarray(outs[0][3])
    return dict(logit=logit, src_logit=slog, w=w, m=m)
