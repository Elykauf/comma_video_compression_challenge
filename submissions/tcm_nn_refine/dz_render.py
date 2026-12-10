import struct
from math import isqrt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dz_bitcoder import Decoder, Models
H, W, NC = (384, 512, 5)

class Block(nn.Module):

    def __init__(self, width, dilation, frame_dim, groups):
        super().__init__()
        self.dw = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width)
        self.pw = nn.Conv2d(width, width, 1)
        self.norm = nn.GroupNorm(groups, width)
        self.film = nn.Linear(frame_dim, 2 * width) if frame_dim else None

    def forward(self, x, frame):
        r = self.norm(self.pw(self.dw(x)))
        if self.film is not None:
            s, b = self.film(frame).chunk(2, dim=1)
            r = r * (1.0 + s[:, :, None, None]) + b[:, :, None, None]
        return x + F.gelu(r)

class Renderer(nn.Module):

    def __init__(self, width=48, dilations=(1, 1, 2, 4), frame_dim=0, frames=600, head_kernel=3):
        super().__init__()
        self.width, self.dilations, self.frame_dim = (width, tuple(dilations), frame_dim)
        self.mix = nn.Conv2d(NC + 4, width, 1)
        self.frame_embed = nn.Embedding(frames, frame_dim) if frame_dim else None
        self.blocks = nn.ModuleList([Block(width, d, frame_dim, max(1, width // 8)) for d in dilations])
        self.head = nn.Conv2d(width, 3, head_kernel, padding=head_kernel // 2)
        yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, H), torch.linspace(-1.0, 1.0, W), indexing='ij')
        self.register_buffer('coords', torch.stack([xx, yy, xx.square(), yy.square()])[None], persistent=False)

    def forward(self, tokens, index):
        x = torch.cat([F.one_hot(tokens, NC).permute(0, 3, 1, 2).to(self.coords.dtype), self.coords.expand(len(tokens), -1, -1, -1)], 1)
        x = self.mix(x)
        frame = self.frame_embed(index) if self.frame_embed is not None else None
        for block in self.blocks:
            x = block(x, frame)
        return torch.sigmoid(self.head(F.gelu(x))) * 255.0

def shapes_of(model):
    return [(name, tuple(p.shape)) for name, p in model.named_parameters()]

def _mag(c, m, ctx, mag):
    n = (mag + 1).bit_length() - 1
    k = 0
    while c.bit(m[ctx, 'u', k], 1 if k < n else 0):
        k += 1
    rest, out = (mag + 1 - (1 << k), 0)
    for i in range(k - 1, -1, -1):
        out = out << 1 | c.bit(m[ctx[0], 'm', k, i], rest >> i & 1)
    return (1 << k) + out - 1

def _int(c, m, ctx, v):
    if not c.bit(m[ctx, 'z'], 1 if v else 0):
        return 0
    neg = c.bit(m[ctx[0], 's'], 1 if v < 0 else 0)
    mag = _mag(c, m, ctx, abs(v) - 1) + 1
    return -mag if neg else mag

def _kind(name):
    parts = name.split('.')
    return parts[-2] + '.' + parts[-1] if parts[0] == 'blocks' else name

def _pass(c, shapes, q):
    enc = q is not None
    m = Models()
    out = {}
    for name, shape in shapes:
        kind = _kind(name)
        rows = shape[0] if len(shape) > 1 else 1
        vals = q[name].reshape(rows, -1).astype(np.int64) if enc else np.zeros((rows, int(np.prod(shape)) // rows), np.int64)
        for r in range(rows):
            acc = 1.0
            for j in range(vals.shape[1]):
                v = _int(c, m, (kind, min(int(acc * 2).bit_length(), 8)), int(vals[r, j]) if enc else 0)
                vals[r, j] = v
                acc = acc * 0.75 + abs(v) * 0.25
        out[name] = vals.reshape(shape)
    return out

# ---------------------------------------------------------------------------------------------
# Second weight coder (tcm_nn_refine).  Same quantised integers, same range decoder; only the
# probability model differs: every weight is a discretised Gaussian whose mean and variance are
# running estimates over the weights decoded so far (per tensor kind, per input column and per
# output row; for the 1x1 convolutions the column / row scales start from the already decoded
# depthwise kernels and norm gains of the same block).  Integer arithmetic only, so the decoded
# weights do not depend on the platform.

GAUSS = 128                              # bit of the dilation-count byte: weights use this coder


def _table(n=512):
    one = 1 << 62
    r, t = 0, one                        # r = exp(-1/8192) = exp(-h^2/2), h = 1/64
    for i in range(1, 8):
        r += t
        t = -t // (8192 * i)
    T, e, m, cum = [0], one, r, 0
    for _ in range(n):                   # T[k] ~ integral_0^{k h} exp(-x^2/2) dx (trapezoid rule)
        e2 = e * m >> 62
        m = (m * r >> 62) * r >> 62
        cum += e + e2
        e = e2
        T.append(cum >> 40)
    return T


_T = _table()
_TN = _T[-1]


def _cdf(x):                             # unnormalised Phi(x / 2^22), in [0, 2 * _TN]
    a = -x if x < 0 else x
    k = a >> 16
    g = _TN if k >= 512 else _T[k] + ((_T[k + 1] - _T[k]) * (a & 65535) >> 16)
    return _TN + g if x >= 0 else _TN - g


class _Fixed:                            # binary decision with a given probability, for the range coder
    __slots__ = ('p',)

    def __init__(self, m0, m1):
        m0 += 1
        m1 += 1
        self.p = min(max(((m0 << 12) + (m0 + m1 >> 1)) // (m0 + m1), 8), 4088)

    def p0(self):
        return self.p

    def update(self, bit):
        pass


def _gauss(c, v, mu, var):
    """integer v ~ N(mu / 2^8, var / 2^16) as binary decisions; a decoder ignores v and returns the value"""
    sig = max(isqrt(var), 64)

    def B(t):                            # CDF at t - 1/2
        return _cdf(((((2 * t - 1) << 7) - mu) << 22) // sig)
    tot = 2 * _TN
    cen = (mu + 128) >> 8
    b0, b1 = B(cen), B(cen + 1)
    if not c.bit(_Fixed(b1 - b0, tot - b1 + b0), v != cen):
        return cen
    s = -1 if c.bit(_Fixed(tot - b1, b0), v < cen) else 1
    a = (v - cen) * s

    def M(lo, hi):                       # mass of cen + s * [lo, hi)
        return B(cen + hi) - B(cen + lo) if s > 0 else B(cen - lo + 1) - B(cen - hi + 1)

    def R(lo):                           # mass of cen + s * [lo, inf)
        return tot - B(cen + lo) if s > 0 else B(cen - lo + 1)
    g = 1
    while c.bit(_Fixed(M(g, 2 * g), R(2 * g)), a >= 2 * g):
        g *= 2
    lo, hi = g, 2 * g
    while hi - lo > 1:
        mid = lo + hi >> 1
        if c.bit(_Fixed(M(lo, mid), M(mid, hi)), a >= mid):
            lo = mid
        else:
            hi = mid
    return cen + s * lo


# per kind: shrinkage strengths (in samples) of the column variance, row variance and column mean
# estimates, and the prior standard deviation; chosen on this renderer's weights
_SHRINK = {'pw.weight': (64, 128, 32, 4), 'dw.weight': (4096, 4096, 4096, 16), 'mix.weight': (6, 4096, 16, 16),
           'head.weight': (16, 64, 4096, 8)}
_SHRINK_VEC = (4, 4096, 64, 10)          # biases and norm parameters
_KIND_PRIOR = 4


def _rank(item):                         # coding order inside a block: dw, norm, pw
    p = item[0].split('.')
    return (int(p[1]), 'dnp'.index(p[2][0])) if p[0] == 'blocks' else (-1 if p[0] == 'mix' else 9, 0)


def _root(xs, sh):                       # (x / mean x) ** (1 / 2**sh), 16 fractional bits
    xs = [(x << 16) * len(xs) // sum(xs) for x in xs]
    for _ in range(sh):
        xs = [isqrt(x << 16) for x in xs]
    return xs


def _gauss_pass(c, shapes, q):
    stats, out = {}, {}
    for name, shape in sorted(shapes, key=_rank):
        kind, n = _kind(name), int(np.prod(shape))
        kc, kr, km, s0 = _SHRINK.get(kind, _SHRINK_VEC)
        rows = shape[0] if len(shape) > 1 else n
        per = n // rows
        tap = per // shape[1] if kind == 'head.weight' else 1
        cpr, rpr = [65536] * (per // tap), [65536] * rows
        if kind == 'pw.weight':          # column scale ~ dw kernel energy, row scale ~ norm gain
            b = name.split('.')[1]
            cpr = _root([sum(x * x for x in r) + 9 for r in out['blocks.%s.dw.weight' % b].reshape(rows, -1).tolist()], 1)
            rpr = _root([x * x + 1 for x in out['blocks.%s.norm.weight' % b].tolist()], 2)
        src = q[name].reshape(-1).tolist() if q is not None else [0] * n
        vals = [0] * n
        f = stats.setdefault(kind, [0, 0, 0])
        csq, cs, cn, rsq = [0] * len(cpr), [0] * len(cpr), [0] * len(cpr), [0] * rows
        for e in range(n):
            r, k = divmod(e, per)
            j = k // tap
            g2 = (f[2] + (_KIND_PRIOR * s0 * s0 << 16)) // (f[0] + _KIND_PRIOR)
            c2 = (csq[j] + (kc * g2 * cpr[j] >> 16)) // (cn[j] + kc)
            r2 = (rsq[r] + (kr * g2 * rpr[r] >> 16)) // (k + kr)
            mu = ((cs[j] << 8) + km * (f[1] << 8) // (f[0] + 1)) // (cn[j] + km)
            v = vals[e] = _gauss(c, src[e], mu, c2 * r2 // g2)
            d2 = ((v << 8) - mu) ** 2
            csq[j] += d2 * g2 // r2
            rsq[r] += d2 * g2 // c2
            cs[j] += v
            cn[j] += 1
            f[0] += 1
            f[1] += v
            f[2] += d2
        out[name] = np.array(vals, dtype=np.int64).reshape(shape)
    return out


def decode(blob):
    width, hk, fdim, nd = struct.unpack_from('<BBBB', blob)
    weights, nd = (_gauss_pass if nd & GAUSS else _pass, nd & GAUSS - 1)
    model = Renderer(width, tuple(blob[4:4 + nd]), fdim, head_kernel=hk)
    shapes = shapes_of(model)
    o = 4 + nd
    steps = np.frombuffer(blob[o:o + 2 * len(shapes)], dtype='<f2').astype(np.float32)
    q = weights(Decoder(blob[o + 2 * len(shapes):]), shapes, None)
    state = {name: torch.from_numpy(q[name].astype(np.float32) * steps[i]) for i, (name, _) in enumerate(shapes)}
    model.load_state_dict(state, strict=True)
    return model.eval()
