"""Per-pair patches for the pairs the nine knobs cannot fit: a coarse flow grid and a coarse luma grid added to the
slave (dz_motion.slave), on top of a tuned carrier.

usage: rx.py out_prefix [key=value ...]
  base=old|<rt4 checkpoint .npz>  pairs=auto|75,139,423  thr=1e-6  lam=2.24e8  gt=path  psteps=4,16
  var=L,EL  adj=a,z  iters=60  final=1

per pair and variant: a continuous fit (Levenberg-Marquardt, autograd jacobian) of knobs + patch, the patch groups are
rounded one after the other with a re-fit of what is still free, then the knobs go through the lattice tuner with the
patch fixed.  The candidate of least
    lam * exact pose distortion + knob bits (with the effect on the next pair's prediction) + patch bits
wins; the unpatched solution stays when nothing beats it."""
import base64
import hashlib
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import kit as K
from kit import D, dev, log, H, W
import dz_motion
import retune as RT
import rtune as R2
from dz_bitcoder import Models, put_int
from frame_utils import rgb_to_yuv6 as _yuv

rgb_to_yuv6 = getattr(_yuv, '__wrapped__', _yuv)
NK, NE, NP = 9, dz_motion.NE, dz_motion.NP
NL = NP - NE
fdev = dev if dev.type == 'cuda' else torch.device('cpu')

out = sys.argv[1]
opt = dict(base='old', pairs='auto', thr='1e-6', lam='2.24e8', gt='', psteps='4,16', var='L,EL', adj='a,z', iters='60',
           final='1')
for a in sys.argv[2:]:
    k, v = a.split('=', 1)
    assert k in opt, k
    opt[k] = v
lam = float(opt['lam'])
es, ls = (int(v) for v in opt['psteps'].split(','))
estep, lstep = np.float32(es / dz_motion.FLOW_ONE), np.float32(ls / dz_motion.LUMA_ONE)
pstep = np.concatenate([np.full(NE, estep, dtype=np.float32), np.full(NL, lstep, dtype=np.float32)])

blob0 = open(D + '/carrier.bin', 'rb').read()
q0, tz_step, step, rho0, mult0 = RT.carrier_parts(blob0, True)
if opt['base'] == 'old':
    y, mult, dbase = q0.copy(), list(mult0), None
else:
    z = np.load(opt['base'])
    assert int(z['done']) == len(q0) and int(z['start']) == 0
    y, mult, dbase = z['y'].astype(np.int64), [int(v) for v in z['mult']], z['d'].astype(np.float64)
n = len(y)
scale = RT.scales(tz_step, step, mult)
conv = 16.0 / np.array(mult, dtype=np.float64)
rho, bits0 = RT.best_rho(y, rho0)
P = np.zeros((n, NP), dtype=np.int64)

kit = K.Kit()
tok = K.load_tokens()
G = np.load(D + '/G.npy') if os.path.exists(D + '/G.npy') else None
GP = (np.load(opt['gt'])[:, :6] if opt['gt'] else np.load(D + '/GP.npy')).astype(np.float64)
if opt['pairs'] == 'auto':
    pairs = np.flatnonzero(dbase > float(opt['thr'])).tolist()
else:
    pairs = sorted(int(v) for v in opt['pairs'].split(','))
log('base %s  mult %s  rho %s  knob bits %.0f  pairs %s  lam %.3g  steps flow %.4f px luma %.3f  dev %s' % (
    opt['base'], mult, rho, bits0, pairs, lam, estep, lstep, dev))

pose = R2.Pose(kit, scale)
boxes = dict(F=R2.Box(2), M=R2.Box(3, cols=(1, 2, 3, 4, 5)))


class PatchPose(R2.Pose):
    """the pose response over the lattice knobs with a fixed patch (decoded values)"""

    def __init__(self, kit, scale32, patch):
        R2.Pose.__init__(self, kit, scale32)
        self.patch = np.asarray(patch, dtype=np.float32)

    def kn(self, Q):
        x = np.asarray(Q).astype(np.float32) * self.scale
        return torch.from_numpy(np.concatenate([x, np.repeat(self.patch[None], len(x), 0)], 1))


class Fit:
    """continuous model of one pair: p = knobs (lattice units), flow grid (px), luma grid (grey levels)"""

    def __init__(self, seen, tok1, gp):
        self.A = seen.detach().to(fdev).clone()[None]
        tk1 = tok1.detach().to(fdev).clone()[None]
        self.hood, self.top = dz_motion.hood_of(tk1)
        self.mr = dz_motion.road_mask(tk1)
        self.sc = torch.from_numpy(np.asarray(scale, dtype=np.float32)).to(fdev)
        self.gp = torch.tensor(np.asarray(gp), dtype=torch.float32, device=dev)
        self.S = np.concatenate([np.array([2000.0] + [30.0] * 8) * conv, np.full(NE, 1.0), np.full(NL, 4.0)])
        self.nj = 0

    def _res(self, p, grad):
        x = torch.tensor(p[:NK], dtype=torch.float32, device=fdev, requires_grad=grad)
        E = torch.tensor(p[NK:NK + NE].reshape(2, dz_motion.QH, dz_motion.QW), dtype=torch.float32, device=fdev, requires_grad=grad)
        L = torch.tensor(p[NK + NE:].reshape(1, dz_motion.PH, dz_motion.PW), dtype=torch.float32, device=fdev, requires_grad=grad)
        kn = (x * self.sc)[None]
        flow = dz_motion.layer_flow(self.mr, kn)
        flow = flow + F.interpolate(E[None], size=(H, W), mode='bilinear', align_corners=True).permute(0, 2, 3, 1)
        tgt = dz_motion.target(self.A, self.hood, self.top, kn[:, 0], flow)
        tgt = tgt + (1.0 - self.hood) * F.interpolate(L[None], size=(H, W), mode='bilinear', align_corners=True)
        tgt = tgt.clamp(0.0, 255.0)
        yuv = rgb_to_yuv6(torch.stack([tgt, self.A], 1).reshape(2, 3, H, W).to(dev)).reshape(1, 12, H // 2, W // 2)
        return kit.net.posenet(yuv)['pose'][0, :6].float() - self.gp, (x, E, L)

    def res(self, p):
        with torch.no_grad():
            return self._res(p, False)[0].cpu().double().numpy()

    def res_jac(self, p):
        self.nj += 1
        r, params = self._res(p, True)
        J = []
        for j in range(6):
            g = torch.autograd.grad(r[j], params, retain_graph=j < 5)
            J.append(torch.cat([v.reshape(-1).cpu() for v in g]).double().numpy())
        return r.detach().cpu().double().numpy(), np.stack(J)

    def lm(self, p0, iters, mask, mu=1e-2, tol=1e-10):
        m, S = mask, self.S
        p = p0.copy()
        r, J = self.res_jac(p)
        c = float(r @ r)
        for _ in range(iters):
            if c / 6 < tol:
                break
            Js = (J * S[None])[:, m]
            Aa = Js.T @ Js
            g = Js.T @ r
            ok = False
            for _ in range(10):
                dp = np.zeros(len(p))
                dp[m] = -np.linalg.solve(Aa + mu * np.eye(int(m.sum())) * max(np.trace(Aa) / m.sum(), 1e-30), g) * S[m]
                p2 = p + dp
                r2 = self.res(p2)
                c2 = float(r2 @ r2)
                if c2 < c:
                    ok = True
                    break
                mu *= 4
            if not ok:
                break
            p, c = p2, c2
            r, J = self.res_jac(p)
            mu = max(mu / 3, 1e-9)
        return p, c / 6


def pred_of(prev):
    return np.array([(rho[k] * int(prev[k])) >> 2 for k in range(NK)], dtype=np.int64)


def models_at(t):
    m = Models()
    for j in range(t):
        pr = pred_of(y[j - 1]) if j else np.zeros(NK, dtype=np.int64)
        for k in range(NK):
            put_int(R2.Count(), m, ('k', k), int(y[j, k] - pr[k]), True)
    return m


def patch_total(Pm):
    """bits the patches add to the carrier: the two step bytes and the coded pass"""
    return 16.0 + RT.patch_bits(Pm) if Pm.any() else 0.0


def fit_variant(fit, y0, groups, adj_free, iters):
    m = np.zeros(NK + NP, dtype=bool)
    m[:6] = True
    m[6:NK] = adj_free
    m[NK:NK + NE] = 'E' in groups
    m[NK + NE:] = 'L' in groups
    p = np.concatenate([np.asarray(y0, dtype=np.float64), np.zeros(NP)])
    if not adj_free:
        p[6:NK] = 0.0
    p, d = fit.lm(p, iters, m)
    tr = ['%.1e' % d]
    for g, a, b, s in (('L', NK + NE, NK + NP, lstep), ('E', NK, NK + NE, estep)):
        if g in groups:
            p[a:b] = np.rint(p[a:b] / s) * float(s)
            m[a:b] = False
            p, d = fit.lm(p, 20, m)
            tr.append('%s>%.1e' % (g, d))
    return p, d, ' '.join(tr)


T0 = time.time()
rows = []
for t in pairs:
    t0 = time.time()
    a = t // 8 * 8
    i = t - a
    tk = torch.from_numpy(tok[a:a + 8]).long().to(dev)
    seen, master = pose.prep(tk, a)
    pred = pred_of(y[t - 1]) if t else np.zeros(NK, dtype=np.int64)
    coster = R2.Coster(models_at(t))

    def knob_bits(yt):
        b = coster.vec(yt - pred)
        if t + 1 < n:
            b += coster.vec(y[t + 1] - pred_of(yt))
        return b

    pbase = patch_total(P)
    pe0 = R2.PairEval(pose, seen[i], master[i], tk[i], GP[t])
    r = pe0.exact(y[t][None])[0]
    d0 = float((r * r).mean())
    b0 = knob_bits(y[t])
    cands = [(lam * d0 + b0, 'keep', y[t].copy(), np.zeros(NP, dtype=np.int64), d0, b0, 0.0)]
    log('pair %d: unpatched d %.3e bits %.1f cost %.1f   knobs %s' % (t, d0, b0, cands[0][0], y[t].tolist()))
    fit = Fit(seen[i], tk[i], GP[t])
    for groups in opt['var'].split(','):
        for adj in opt['adj'].split(','):
            t1 = time.time()
            p, dfit, tr = fit_variant(fit, y[t], groups, adj == 'a', int(opt['iters']))
            Pq = np.rint(p[NK:] / pstep).astype(np.int64)
            Pm = P.copy()
            Pm[t] = Pq
            pb = patch_total(Pm) - pbase
            pe = R2.PairEval(PatchPose(kit, scale, Pq.astype(np.float32) * pstep), seen[i], master[i], tk[i], GP[t])
            rc = pe.fast(p[:NK][None])[0]
            yr = np.rint(p[:NK]).astype(np.int64)
            r = pe.exact(yr[None])[0]
            best = (lam * float((r * r).mean()) + knob_bits(yr) + pb, groups + adj + '.', yr, Pq, float((r * r).mean()), knob_bits(yr), pb)
            for bx in ('F', 'M'):
                yy, info = R2.tune_pair(pe, boxes[bx], yr, pred, coster, lam)
                c = (lam * info['d'] + knob_bits(yy) + pb, groups + adj + bx, yy, Pq, info['d'], knob_bits(yy), pb)
                if c[0] < best[0]:
                    best = c
            cands.append(best)
            log('  %s: fit %s (slave: %.1e) | rounded knobs d %.3e | best %s d %.3e knob bits %.1f patch bits %.1f cost %.1f | sum|E| %d max %d  sum|L| %d max %d | %.0fs' % (
                groups + adj, tr, float((rc * rc).mean()), float((r * r).mean()), best[1], best[4], best[5], best[6], best[0],
                np.abs(Pq[:NE]).sum(), np.abs(Pq[:NE]).max(), np.abs(Pq[NE:]).sum(), np.abs(Pq[NE:]).max(), time.time() - t1))
    cands.sort(key=lambda c: c[0])
    c = cands[0]
    log('pair %d -> %s  d %.3e -> %.3e  knob bits %.1f -> %.1f  patch bits %.1f  cost %.1f -> %.1f   knobs %s  (%.0fs, %d jacobians)' % (
        t, c[1], d0, c[4], b0, c[5], c[6], lam * d0 + b0, c[0], c[2].tolist(), time.time() - t0, fit.nj))
    rows.append((t, c[1], d0, c[4], lam * d0 + b0 - c[0]))
    y[t], P[t] = c[2], c[3]

gain_bits = sum(r[4] for r in rows)
log('---- patched %s   saved cost %.0f bits   distortion sum %.3e -> %.3e   %.0fs' % (
    [(r[0], r[1]) for r in rows], gain_bits, sum(r[2] for r in rows), sum(r[3] for r in rows), time.time() - T0))
rho2, b2 = RT.best_rho(y, rho)
blob = RT.encode_carrier(y, tz_step, step, rho2, mult, patch=P, psteps=(es, ls))
x = dz_motion.decode_blob(blob)
assert x.dtype == np.float32 and np.array_equal(x[:, :NK], y.astype(np.float32) * scale)
if P.any():
    assert x.shape[1] == NK + NP and np.array_equal(x[:, NK:], P.astype(np.float32) * pstep)
log('rho %s -> %s   knob bits %.0f   patch bits %.0f   carrier %d bytes (old %d)' % (rho, rho2, b2, patch_total(P), len(blob), len(blob0)))
open(out + '.carrier.bin', 'wb').write(blob)
np.savez(out + '.npz', y=y, P=P, mult=np.array(mult), psteps=np.array([es, ls]), rho=np.array(rho2))
nb = 111949 - len(blob0) + len(blob)
if opt['final'] == '1' and G is not None and len(G) == n:
    with torch.inference_mode():
        kit.knobs = torch.as_tensor(x).to(dev)
        _, err1, pd1, _ = kit.run(tok, G, GP.astype(np.float32), frames=np.arange(n))
    np.save(out + '.pd.npy', pd1)
    top = np.argsort(pd1)[::-1][:6]
    log('verify (render + nets like evaluate): pose %.4e   seg errors %d   largest pairs %s' % (
        pd1.mean(), err1.sum(), [(int(j), '%.2e' % pd1[j]) for j in top]))
    if dbase is not None:
        keep = np.ones(n, dtype=bool)
        keep[pairs] = False
        log('max |base tuner d - verify d| over untouched pairs %.2e' % np.abs(pd1 - dbase)[keep].max())
    log('archive bytes %d -> %d   score -> %.6f' % (111949, nb, K.score(err1.sum(), pd1.mean(), nb)))
log('CARRIER_SHA256 ' + hashlib.sha256(blob).hexdigest())
log('CARRIER_B64 ' + base64.b64encode(blob).decode())
