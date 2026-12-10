"""Rate-aware knob tuner.  Per pair, pick the lattice point that minimises
    lam * pose_distortion + carrier bits (current adaptive model state)
using a quadratic local model of the PoseNet response over the 8 coarse knobs, a slaved tz
(pose dim 0), enumeration of a lattice box and real evaluations of the best candidates."""
import math

import numpy as np
import torch

from kit import H, W, dev, log
import dz_motion
from dz_bitcoder import put_int, PROB_BITS
from frame_utils import rgb_to_yuv6

NK = 9
NC = 8          # coarse knobs 1..8
HT = 16         # tz half step (lattice units) for the model
CH = 48         # evaluation chunk


class Peek:
    """coder stand-in: code length without touching the models"""
    __slots__ = ('bits',)

    def __init__(self):
        self.bits = 0.0

    def encode(self, model, bit):
        p0 = model.p0() / (1 << PROB_BITS)
        self.bits -= math.log2(1.0 - p0 if bit else p0)


class Count(Peek):
    __slots__ = ()

    def encode(self, model, bit):
        Peek.encode(self, model, bit)
        model.update(bit)


class Coster:
    def __init__(self, models):
        self.models = models
        self.cache = {}

    def one(self, k, v):
        key = (k, int(v))
        c = self.cache.get(key)
        if c is None:
            p = Peek()
            put_int(p, self.models, ('k', k), int(v), True)
            c = self.cache[key] = p.bits
        return c

    def vec(self, res):
        return sum(self.one(k, res[k]) for k in range(NK))


class Box:
    """lattice box of half width R over the coarse knobs `cols`"""

    def __init__(self, R, cols=tuple(range(1, NK))):
        self.cols = list(cols)
        self.n = n = len(self.cols)
        g = np.arange(-R, R + 1, dtype=np.float32)
        self.R = R
        self.D = np.ascontiguousarray(np.stack(np.meshgrid(*([g] * n), indexing='ij'), -1).reshape(-1, n))
        self.iu = np.triu_indices(n, 1)
        self.P = np.ascontiguousarray(np.concatenate([0.5 * self.D * self.D, self.D[:, self.iu[0]] * self.D[:, self.iu[1]]], 1))
        self.I = (self.D + R).astype(np.int64)


class Pose:
    """PoseNet response of one pair as a function of the lattice knobs"""

    def __init__(self, kit, scale32):
        self.kit = kit
        self.scale = np.asarray(scale32, dtype=np.float32)

    def kn(self, Q):
        return torch.from_numpy(np.asarray(Q).astype(np.float32) * self.scale)

    @torch.inference_mode()
    def prep(self, tok8, s):
        sem = self.kit.renderer(tok8, torch.arange(s, s + tok8.shape[0], device=dev))
        master = self.kit.dither.full(sem)
        seen = torch.nn.functional.interpolate(master.float(), size=(H, W), mode='bilinear')
        return seen, master

    def _slave(self, seen, tok, kn):
        if dev.type == 'mps':
            return dz_motion.slave(seen.cpu(), tok.cpu(), kn).to(dev)
        return dz_motion.slave(seen, tok, kn.to(dev))

    @torch.inference_mode()
    def fast(self, seen, tok, Q):
        C = Q.shape[0]
        A = seen[None].expand(C, -1, -1, -1)
        tgt = self._slave(A, tok[None].expand(C, -1, -1), self.kn(Q)).clamp(0.0, 255.0)
        y = rgb_to_yuv6(torch.stack([tgt, A], 1).reshape(2 * C, 3, H, W)).reshape(C, 12, H // 2, W // 2)
        return self.kit.net.posenet(y)['pose'][:, :6].float().cpu().double().numpy()

    @torch.inference_mode()
    def exact(self, seen, master, tok, Q):
        C = Q.shape[0]
        A = seen[None].expand(C, -1, -1, -1)
        tgt = self._slave(A, tok[None].expand(C, -1, -1), self.kn(Q))
        sl = self.kit.dither.full(tgt)
        x = torch.stack([sl, master[None].expand(C, -1, -1, -1)], 1).float()
        return self.kit.net.posenet(self.kit.net.posenet.preprocess_input(x))['pose'][:, :6].float().cpu().double().numpy()


class PairEval:
    def __init__(self, pose, seen, master, tok, gp):
        self.pose, self.seen, self.master, self.tok = pose, seen, master, tok
        self.gp = np.asarray(gp, dtype=np.float64)
        self.n = 0
        self.nx = 0

    def fast(self, Y):
        Y = np.atleast_2d(Y)
        self.n += len(Y)
        return np.concatenate([self.pose.fast(self.seen, self.tok, Y[a:a + CH]) for a in range(0, len(Y), CH)]) - self.gp

    def exact(self, Y):
        Y = np.atleast_2d(Y)
        self.nx += len(Y)
        return np.concatenate([self.pose.exact(self.seen, self.master, self.tok, Y[a:a + 8]) for a in range(0, len(Y), 8)]) - self.gp


def build_model(pe, yb, box):
    n = box.n
    eye = np.eye(NK, dtype=np.int64)
    pts = [yb]
    for k in box.cols:
        pts += [yb + eye[k], yb - eye[k]]
    for a, b in zip(*box.iu):
        pts.append(yb + eye[box.cols[a]] + eye[box.cols[b]])
    pts += [yb + HT * eye[0], yb - HT * eye[0]]
    F = pe.fast(np.array(pts))
    r0 = F[0]
    Fp, Fm = F[1:2 * n + 1:2], F[2:2 * n + 1:2]
    J = ((Fp - Fm) / 2.0).T                                   # 6 x n
    Hd = (Fp + Fm - 2.0 * r0).T                               # 6 x n
    m = len(box.iu[0])
    Ho = (F[2 * n + 1:2 * n + 1 + m] - Fp[box.iu[0]] - Fp[box.iu[1]] + r0).T
    Jtz = (F[-2] - F[-1]) / (2.0 * HT)
    return r0, J, np.concatenate([Hd, Ho], 1), Jtz


def propose(box, model, tab, lam, topk, quad=True):
    r0, J, Hv, Jtz = model
    R = box.D @ J.T.astype(np.float32)
    if quad:
        R += box.P @ Hv.T.astype(np.float32)
    R += r0[None].astype(np.float32)
    dtz = -np.rint(R[:, 0] / np.float32(Jtz[0]))
    R += dtz[:, None] * Jtz[None].astype(np.float32)
    d = (R * R).mean(1)
    bits = np.zeros(len(d), dtype=np.float32)
    for k in range(box.n):
        bits += np.asarray(tab[k], dtype=np.float32)[box.I[:, k]]
    cost = lam * d + bits
    idx = np.argpartition(cost, topk)[:topk]
    idx = idx[np.argsort(cost[idx])]
    return box.D[idx].astype(np.int64), dtz[idx].astype(np.int64), R[idx].astype(np.float64), cost[idx]


def verify(pe, Y, slope0, iters=2):
    """refine tz of each candidate by secant steps on pose dim 0"""
    Y = Y.copy()
    r = pe.fast(Y)
    first = r.copy()
    slope = np.full(len(Y), slope0)
    for _ in range(iters):
        st = -np.rint(r[:, 0] / slope).astype(np.int64)
        m = np.nonzero(st)[0]
        if not len(m):
            break
        Y2 = Y[m].copy()
        Y2[:, 0] += st[m]
        r2 = pe.fast(Y2)
        s2 = (r2[:, 0] - r[m, 0]) / st[m]
        ok = (s2 / slope0 > 0.3) & (s2 / slope0 < 3.0)
        slope[m[ok]] = s2[ok]
        better = (r2 * r2).mean(1) < (r[m] * r[m]).mean(1)
        Y[m[better]] = Y2[better]
        r[m[better]] = r2[better]
    return Y, r, first


def tune_pair(pe, box, y0, pred, coster, lam, rounds=4, topk=16, exact_top=6, quad=True, stats=None):
    pred = np.asarray(pred, dtype=np.int64)
    pool = {}

    def add(Y, Rr):
        for y, r in zip(Y, Rr):
            d = float((r * r).mean())
            b = coster.vec(y - pred)
            pool[tuple(int(v) for v in y)] = (lam * d + b, d, b)

    yb = np.asarray(y0, dtype=np.int64).copy()
    based = set()
    for it in range(rounds):
        key = tuple(int(v) for v in yb)
        if key in based:
            break
        based.add(key)
        model = build_model(pe, yb, box)
        tab = [[coster.one(k, int(yb[k]) + j - int(pred[k])) for j in range(-box.R, box.R + 1)] for k in box.cols]
        Dc, dtz, Rp, cp = propose(box, model, tab, lam, topk, quad)
        Y = np.repeat(yb[None], len(Dc), 0)
        Y[:, 0] += dtz
        Y[:, box.cols] += Dc
        Y, Rr, first = verify(pe, Y, model[3][0])
        if stats is not None:
            e = first - Rp
            stats.append((np.abs(Dc).max(), np.sqrt((e[:, 1:] ** 2).mean()), np.sqrt((e[:, 0] ** 2).mean()),
                          np.sqrt((Rp[:, 1:] ** 2).mean()), np.sqrt((first[:, 1:] ** 2).mean())))
        add(Y, Rr)
        yb = np.array(min(pool, key=lambda k: pool[k][0]), dtype=np.int64)
    keys = sorted(pool, key=lambda k: pool[k][0])[:exact_top]
    Ye = np.array(keys, dtype=np.int64)
    best = Ye[0]
    Ye = np.concatenate([Ye, best[None] + np.array([[1] + [0] * NC, [-1] + [0] * NC])])
    Re = pe.exact(Ye)
    de = (Re * Re).mean(1)
    be = np.array([coster.vec(y - pred) for y in Ye])
    ce = lam * de + be
    j = int(ce.argmin())
    return Ye[j], dict(d=float(de[j]), bits=float(be[j]), cost=float(ce[j]), fast_d=pool[keys[0]][1], rounds=len(based),
                       dfx=float(np.sqrt(((Re[0] - 0) ** 2).mean())), pick=j, nfast=pe.n, nexact=pe.nx,
                       gap=float(de[0] - pool[keys[0]][1]))


# ---- continuation: move a solution along the zero-residual manifold --------------------------------
# tz only moves pose dim 0, so dims 1..5 are solved with the five main coarse knobs and tz is fixed afterwards
COARSE = (1, 2, 3, 4, 5)
CAP = 12.0


def jac_c(pe, x, cols=COARSE):
    pts = []
    for k in cols:
        e = np.zeros(NK)
        e[k] = 1.0
        pts += [x + e, x - e]
    F = pe.fast(np.array(pts))
    return np.stack([(F[2 * i] - F[2 * i + 1]) / 2.0 for i in range(len(cols))], 1)      # 6 x len(cols)


def tz_fix(pe, x, r=None, slope=-3.6e-4, iters=3, tol=1.5e-4):
    x = x.copy()
    if r is None:
        r = pe.fast(x[None])[0]
    for _ in range(iters):
        if abs(r[0]) < tol:
            break
        st = float(np.clip(-r[0] / slope, -6000.0, 6000.0))
        x2 = x.copy()
        x2[0] += st
        r2 = pe.fast(x2[None])[0]
        s2 = (r2[0] - r[0]) / st
        if 0.3 < s2 / -3.6e-4 < 3.0:
            slope = s2
        if abs(r2[0]) < abs(r[0]):
            x, r = x2, r2
    return x, r, slope


def newton_c(pe, x, iters=5, tol=1e-9, J=None, cols=COARSE):
    """solve pose dims 1..5 = 0 over the coarse knobs `cols` (continuous lattice units)"""
    x = np.asarray(x, dtype=np.float64).copy()
    cols = list(cols)
    r = pe.fast(x[None])[0]
    d = float((r[1:] ** 2).mean())
    for _ in range(iters):
        if d < tol:
            break
        if J is None:
            J = jac_c(pe, x, cols)[1:]
        dx = np.linalg.lstsq(J, -r[1:], rcond=None)[0]
        sc = min(1.0, CAP / max(float(np.abs(dx).max()), 1e-12))
        ok = False
        for _ in range(4):
            x2 = x.copy()
            x2[cols] += sc * dx
            r2 = pe.fast(x2[None])[0]
            d2 = float((r2[1:] ** 2).mean())
            if d2 < d:
                ok = True
                break
            sc *= 0.5
        if not ok:
            J = None
            continue
        s = x2[cols] - x[cols]
        J = J + np.outer((r2[1:] - r[1:]) - J @ s, s) / float(s @ s)
        x, r, d = x2, r2, d2
    return x, r, d, J


def shrink(pe, x, which, da=6.0, da_min=0.75, tol=2e-9, J=None, slope=-3.6e-4):
    """continuation along the zero-residual manifold that scales the knobs `which` towards 0 (step control,
    stops at a fold); x must be a solution.  returns x (last feasible point), reached, trace, J, slope"""
    which = list(which)
    good = np.asarray(x, dtype=np.float64).copy()
    da0 = da
    trace = []
    while np.abs(good[which]).max() > 0:
        amax = float(np.abs(good[which]).max())
        x = good.copy()
        x[which] = good[which] * max(0.0, 1.0 - da / amax)
        x, r, d, J2 = newton_c(pe, x, J=J)
        if d > tol:
            x, r, d, J2 = newton_c(pe, x, J=None)
        if d <= tol:
            x, r, slope = tz_fix(pe, x, r, slope, iters=1)
            good, J = x, J2
            trace.append(d)
            da = min(da * 1.5, da0)
        else:
            trace.append(-d)
            da *= 0.5
            J = None
            if da < da_min:
                break
    return good, not np.abs(good[which]).max() > 0, trace, J, slope


def zero_adjusters(pe, y0, which=(6, 7, 8), da=6.0):
    """from the solution near y0 to one with as many of the knobs `which` at 0 as the manifold allows"""
    x = np.asarray(y0, dtype=np.float64).copy()
    x, r, slope = tz_fix(pe, x)
    x, r, d, J = newton_c(pe, x, iters=8)
    trace = [d]
    if d > 2e-9:
        return x, d, trace, False
    x, done, tr, J, slope = shrink(pe, x, which, da=da, J=J, slope=slope)
    trace += tr
    if not done:
        for k in sorted((k for k in which if abs(x[k]) > 0), key=lambda k: abs(x[k])):
            x, _, tr, J, slope = shrink(pe, x, [k], da=da, J=None, slope=slope)
            trace += tr
    x, r, slope = tz_fix(pe, x, None, slope)
    return x, float((r[1:] ** 2).mean()), trace, not np.abs(x[list(which)]).max() > 0
