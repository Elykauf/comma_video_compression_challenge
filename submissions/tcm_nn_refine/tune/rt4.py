"""Sequential rate-aware carrier tuning over all pairs, restartable.

usage: rt4.py out_prefix [key=value ...]
  n=600 start=0 lam=2.0e8 mult=16,8,16,32,16,16,32,32,32 pol=oF,zF,zM,oM gt=path final=1 fresh=0 pre=0

per pair: candidates = start ('o' old solution on the new lattice, 'z' old solution with the adjusters continued
to zero) x box ('F' all 8 coarse knobs R=2, 'M' the 5 main knobs R=3 with the adjusters frozen); the candidate of
least  lam * exact pose distortion + carrier bits (adaptive model state)  is kept.
pre=1 (for a renderer other than the one the old carrier was made for): the old solution is first moved back onto
the zero-residual manifold of the new renderer before the boxes are laid: tz, then up to eight rounds of Newton
and tz, the first three over the five main knobs and the rest over all eight, until the mean squared residual of
the five other pose outputs is below 1e-9.
the state is checkpointed after every batch of 8 pairs (out_prefix.npz)."""
import base64
import os
import sys
import time

import numpy as np
import torch

import kit as K
from kit import D, dev, log
import dz_motion
import retune as RT
import rtune as R2
from dz_bitcoder import Models, put_int

out = sys.argv[1]
opt = dict(n='600', start='0', lam='2.0e8', mult='16,8,16,32,16,16,32,32,32', pol='oF,zF,zM,oM', gt='', final='1',
           fresh='0', pre='0')
for a in sys.argv[2:]:
    k, v = a.split('=', 1)
    assert k in opt, k
    opt[k] = v
n, start, lam = int(opt['n']), int(opt['start']), float(opt['lam'])
mult = [int(v) for v in opt['mult'].split(',')]
pol = opt['pol'].split(',')
assert start % 8 == 0 and len(mult) == 9

blob0 = open(D + '/carrier.bin', 'rb').read()
q, tz_step, step, rho, mult0 = RT.carrier_parts(blob0, True)
assert mult0 == [16] * 9
scale = RT.scales(tz_step, step, mult)
conv = 16.0 / np.array(mult, dtype=np.float64)                 # old lattice units -> new lattice units
old_bits = RT.carrier_bits(q[start:start + n], rho, per_pair=True)

kit = K.Kit()
tok = K.load_tokens()
if opt['gt']:
    GP = np.load(opt['gt'])[:, :6].astype(np.float64)
    G = np.load(D + '/G.npy') if os.path.exists(D + '/G.npy') else None
elif os.path.exists(D + '/GP.npy'):
    GP = np.load(D + '/GP.npy').astype(np.float64)
    G = np.load(D + '/G.npy')
else:
    t0 = time.time()
    G, GM, GP = kit.ground_truth()
    np.save(D + '/G.npy', G)
    np.save(D + '/GM.npy', GM)
    np.save(D + '/GP.npy', GP)
    GP = GP.astype(np.float64)
    log('ground truth %.0fs' % (time.time() - t0))
log('pairs %d..%d lam %.3g mult %s pol %s  old bits/pair %.2f  dev %s' % (start, start + n, lam, mult, pol,
                                                                         old_bits.mean(), dev))

pose = R2.Pose(kit, scale)
boxes = dict(F=R2.Box(2), M=R2.Box(3, cols=(1, 2, 3, 4, 5)))
da = 6.0 * float(conv[6:].min())

ynew = np.zeros((n, 9), dtype=np.int64)
dex = np.zeros(n)
bex = np.zeros(n)
tag = np.zeros(n, dtype='U2')
secs = np.zeros(n)
done = 0
ck = out + '.npz'
if os.path.exists(ck) and opt['fresh'] != '1':
    z = np.load(ck)
    assert z['mult'].tolist() == mult and int(z['start']) == start and float(z['lam']) == lam
    done = min(int(z['done']), n) // 8 * 8
    ynew[:done], dex[:done], bex[:done], tag[:done], secs[:done] = (z[k][:done] for k in ('y', 'd', 'b', 'tag', 'secs'))
    log('resume at %d' % done)

models = Models()


def feed(j):
    """update the adaptive models with pair j; returns its bits per knob"""
    b = np.zeros(9)
    for k in range(9):
        c = R2.Count()
        put_int(c, models, ('k', k), int(ynew[j, k]) - (rho[k] * (int(ynew[j - 1, k]) if j else 0) >> 2), True)
        b[k] = c.bits
    return b


kb = np.zeros(9)
for j in range(done):
    kb += feed(j)

for a in range(start + done, start + n, 8):
    tk = torch.from_numpy(tok[a:a + 8]).long().to(dev)
    seen, master = pose.prep(tk, a)
    for i in range(min(8, start + n - a)):
        t = a + i
        j = t - start
        t0 = time.time()
        pred = np.array([(rho[k] * (int(ynew[j - 1, k]) if j else 0)) >> 2 for k in range(9)], dtype=np.int64)
        pe = R2.PairEval(pose, seen[i], master[i], tk[i], GP[t])
        xo = q[t] * conv
        note = ''
        if opt['pre'] == '1':
            r0 = pe.fast(xo[None])[0]
            x, r, slope = R2.tz_fix(pe, xo)
            for turn in range(1, 9):
                x, r, d, _ = R2.newton_c(pe, x, iters=8, cols=R2.COARSE if turn < 4 else (1, 2, 3, 4, 5, 6, 7, 8))
                x, r, slope = R2.tz_fix(pe, x, r, slope)
                if (r[1:] ** 2).mean() < 1e-9:
                    break
            note = ' pre %.0e>%.0e/%.0f/%d' % ((r0 * r0).mean(), (r * r).mean(), np.abs(x - xo)[1:].max(), turn)
            xo = x
        st = dict(o=np.rint(xo).astype(np.int64))
        if any(p[0] == 'z' for p in pol) and q[t, 6:].any():
            x, zd, tr, full = R2.zero_adjusters(pe, xo, da=da)
            yz = np.rint(x).astype(np.int64)
            if not np.array_equal(yz[6:], st['o'][6:]):
                st['z'] = yz
            note += ' z%s%d/%.0e' % ('F' if full else 'p', len(tr), zd)
        cands = []
        seen_keys = set()
        for p in pol:
            s0 = p[0] if p[0] in st else 'o'
            key = s0 + p[1]
            if key in seen_keys:
                continue
            seen_keys.add(key)
            y, info = R2.tune_pair(pe, boxes[p[1]], st[s0], pred, R2.Coster(models), lam)
            cands.append((info['cost'], key, y, info))
        cands.sort(key=lambda c: c[0])
        cost, key, y, info = cands[0]
        ynew[j], dex[j], bex[j], tag[j] = y, info['d'], info['bits'], key
        kb += feed(j)
        secs[j] = time.time() - t0
        alt = ' '.join('%s:%.1f/%.1f' % (c[1], c[3]['d'] * 1e9, c[3]['bits']) for c in cands)
        log(f"pair {t}: {key} d {info['d']:.2e} bits {info['bits']:.1f} (old {old_bits[j]:.1f}) adj {q[t, 6:].tolist()}->{y[6:].tolist()}{note} [{alt}] ev {pe.n}/{pe.nx} {secs[j]:.1f}s")
    done = min(a + 8, start + n) - start
    np.savez(ck, y=ynew, d=dex, b=bex, tag=tag, secs=secs, done=done, mult=np.array(mult), start=start, lam=lam)
    m = slice(0, done)
    log('== %d/%d  mean d %.3e  bits/pair %.2f (old %.2f)  %.1fs/pair  eta %.0fs' % (
        done, n, dex[m].mean(), bex[m].mean(), old_bits[m].mean(), secs[m].mean(), (n - done) * secs[m].mean()))

log('---- n %d start %d lam %.3g mult %s pol %s' % (n, start, lam, mult, pol))
log('mean exact d %.4e   bits/pair new %.2f  old %.2f   per knob %s' % (dex.mean(), bex.mean(), old_bits.mean(), (kb / n).round(2).tolist()))
u, c = np.unique(tag, return_counts=True)
log('chosen: %s   pairs with adjusters: old %d new %d' % (dict(zip(u.tolist(), c.tolist())), q[start:start + n, 6:].any(1).sum(), ynew[:, 6:].any(1).sum()))
pose_t = (10 * dex.mean()) ** 0.5
rate_t = 25 * bex.mean() * 600 / 8 / 37545489
log('score terms (as if all 600 like these): pose %.4e  rate %.4e  total %.5e   (old rate %.4e)' % (
    pose_t, rate_t, pose_t + rate_t, 25 * old_bits.mean() * 600 / 8 / 37545489))
log('time/pair %.2fs' % secs.mean())

if opt['final'] == '1':
    rho2, b2 = RT.best_rho(ynew, rho)
    blob = RT.encode_carrier(ynew, tz_step, step, rho2, mult)
    x = dz_motion.decode_blob(blob)
    assert x.dtype == np.float32 and np.array_equal(x, ynew.astype(np.float32) * scale)
    log('rho %s -> %s   ideal bits %.0f (rho old %.0f)   carrier %d bytes (old %d for 600)' % (
        rho, rho2, b2, RT.carrier_bits(ynew, rho), len(blob), len(blob0)))
    open(out + '.carrier.bin', 'wb').write(blob)
    if G is not None and n % 8 == 0:
        xfull = dz_motion.decode_blob(blob0)
        frames = np.arange(start, start + n)
        with torch.inference_mode():
            kit.knobs = torch.as_tensor(xfull).to(dev)
            _, err0, pd0, _ = kit.run(tok[start:start + n], G, GP.astype(np.float32), frames=frames)
            xfull[start:start + n] = x
            kit.knobs = torch.as_tensor(xfull).to(dev)
            _, err1, pd1, _ = kit.run(tok[start:start + n], G, GP.astype(np.float32), frames=frames)
        log('verify (render + nets like evaluate): pose old %.4e new %.4e (tuner said %.4e)   seg errors old %d new %d' % (
            pd0.mean(), pd1.mean(), dex.mean(), err0.sum(), err1.sum()))
        log('max |tuner d - verify d| %.2e' % np.abs(pd1 - dex).max())
        if n == 600 and start == 0:
            nb = 111949 - len(blob0) + len(blob)
            log('archive bytes %d -> %d   score %.6f -> %.6f' % (111949, nb, K.score(err0.sum(), pd0.mean(), 111949), K.score(err1.sum(), pd1.mean(), nb)))
    if n == 600 and start == 0:
        log('CARRIER_B64 ' + base64.b64encode(blob).decode())
