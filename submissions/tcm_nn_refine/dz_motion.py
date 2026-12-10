import struct
import numpy as np
import torch
from torch.nn import functional as F
from dz_bitcoder import Decoder, Models, put_int, put_uint
EH, EW = (384, 512)
FX, CX, V0 = (400.0, 256.0, 174.0)
UNIT = 20.0
KNOBS = ('tz', 'roll', 'far dx', 'far dy', 'road dx', 'road dy', 'road shear x', 'road shear y', 'far zoom')

def pixel_grid(dev):
    v, u = torch.meshgrid(torch.arange(EH, device=dev) + 0.5, torch.arange(EW, device=dev) + 0.5, indexing='ij')
    return (u, v)

def hood_of(tok):
    hood = tok == 4
    first = torch.where(hood.any(1), hood.float().argmax(1), torch.full_like(hood[:, 0], EH, dtype=torch.long)).float()
    return (hood[:, None].float(), first - 1.5)

def road_mask(tok):
    m = (tok <= 1).float()[:, None]
    for _ in range(2):
        m = F.avg_pool2d(F.pad(m, (2, 2, 2, 2), mode='replicate'), 5, 1)
    return m[:, 0]

def layer_flow(mr, x):
    u, v = pixel_grid(mr.device)
    du, dv = ((u - CX)[None], (v - V0)[None])
    ms = 1.0 - mr
    shear = dv.clamp_min(0.0) / 50.0

    def k(i):
        return x[:, i, None, None]
    fu = -k(1) * dv / 100.0 + ms * (k(2) + k(8) * du / 100.0) + mr * (k(4) + k(6) * shear)
    fv = k(1) * du / 100.0 + ms * (k(3) + k(8) * dv / 100.0) + mr * (k(5) + k(7) * shear)
    return UNIT * torch.stack([fu, fv], -1)

def soften(A, passes=1):
    for _ in range(passes):
        A = F.avg_pool2d(F.pad(A, (1, 1, 1, 1), mode='replicate'), 3, 1)
    return A

def target(A, hood, top, tz, flow, passes=1):
    u, v = pixel_grid(A.device)
    rho = ((v - V0) / FX).clamp_min(0.0)
    z = (1.0 + tz[:, None, None] * rho[None]).clamp_min(0.001)
    um = (u[None] - CX) / z + CX
    vm = (v[None] - V0) / z + V0
    if flow is not None:
        um = um + flow[..., 0]
        vm = vm + flow[..., 1]
    vm = torch.minimum(vm, top[:, None, :])
    grid = torch.stack([um / EW * 2 - 1, vm / EH * 2 - 1], -1)
    s = F.grid_sample(soften(A, passes), grid, mode='bilinear', padding_mode='border', align_corners=False)
    return hood * A + (1.0 - hood) * s

QH, QW = (3, 4)
PH, PW = (6, 8)
NE = 2 * QH * QW
NP = NE + PH * PW

def slave(seen, tok, x):
    """x: one row per pair, the knobs and optionally a patch (a coarse flow grid in pixels, then a coarse
    luma grid in grey levels); rows whose patch is all zero are rendered exactly as without one"""
    hood, top = hood_of(tok)
    flow = layer_flow(road_mask(tok), x)
    K = len(KNOBS)
    on = x[:, K:].abs().sum(1) > 0
    if on.any():
        grid = F.interpolate(x[on, K:K + NE].reshape(-1, 2, QH, QW), size=(EH, EW), mode='bilinear', align_corners=True)
        flow[on] = flow[on] + grid.permute(0, 2, 3, 1)
    out = target(seen, hood, top, x[:, 0], flow)
    if on.any():
        grid = F.interpolate(x[on, K + NE:].reshape(-1, 1, PH, PW), size=(EH, EW), mode='bilinear', align_corners=True)
        out[on] = out[on] + (1.0 - hood[on]) * grid
    return out
RHO_NUM = (0, 1, 2, 3, 4)
HEAD = struct.Struct('<Hff')
PER_KNOB = 32768
PATCH = 16384
STEP_ONE = 16
FLOW_ONE, LUMA_ONE = (64, 8)

def _knob_pass(coder, models, q, rho, encode):
    N, K = q.shape
    for t in range(N):
        for k in range(K):
            pred = rho[k] * (int(q[t - 1, k]) if t else 0) >> 2
            if encode:
                put_int(coder, models, ('k', k), int(q[t, k]) - pred, True)
            else:
                q[t, k] = pred + put_int(coder, models, ('k', k), 0, False)

def _flag(coder, models, ctx, value, encode):
    if encode:
        coder.encode(models[ctx], value)
        return value
    return coder.decode(models[ctx])

def _patch_pass(coder, models, p, encode):
    """patched pairs in increasing order: the gap to the previous one, then per group (flow grid, luma grid)
    a flag and, when it is set, the group's values"""
    rows = np.flatnonzero(p.any(1)) if encode else ()
    t = -1
    for i in range(put_uint(coder, models, ('pn',), len(rows), encode)):
        t += 1 + put_uint(coder, models, ('pt',), int(rows[i]) - t - 1 if encode else 0, encode)
        for g, (a, b) in enumerate(((0, NE), (NE, NP))):
            if _flag(coder, models, ('pg', g), int(p[t, a:b].any()), encode):
                for j in range(a, b):
                    p[t, j] = put_int(coder, models, ('pv', g), int(p[t, j]), encode)

def decode_blob(blob):
    """header: pair count, tz step, step; one predictor byte per knob; when PER_KNOB is set in the pair count,
    one step multiplier per knob in units of 1/STEP_ONE (the knob's step is the header step times that); when
    PATCH is set, the flow and luma patch steps in units of 1/FLOW_ONE pixel and 1/LUMA_ONE grey level, and
    the patches follow the knobs in the coded stream (the rows then carry NP patch columns after the knobs)"""
    N, tz_step, step = HEAD.unpack_from(blob)
    K = len(KNOBS)
    pos = HEAD.size
    rho = list(blob[pos:pos + K])
    pos += K
    mult = [STEP_ONE] * K
    if N & PER_KNOB:
        mult = list(blob[pos:pos + K])
        pos += K
    psteps = None
    if N & PATCH:
        psteps = (np.float32(blob[pos] / FLOW_ONE), np.float32(blob[pos + 1] / LUMA_ONE))
        pos += 2
    N &= PATCH - 1
    q = np.zeros((N, K), dtype=np.int64)
    coder, models = (Decoder(blob[pos:]), Models())
    _knob_pass(coder, models, q, rho, False)
    x = q.astype(np.float32)
    for k in range(K):
        x[:, k] *= np.float32(step if k else tz_step) * np.float32(mult[k] / STEP_ONE)
    if psteps is not None:
        p = np.zeros((N, NP), dtype=np.int64)
        _patch_pass(coder, models, p, False)
        p = p.astype(np.float32)
        p[:, :NE] *= psteps[0]
        p[:, NE:] *= psteps[1]
        x = np.concatenate([x, p], 1)
    return x
