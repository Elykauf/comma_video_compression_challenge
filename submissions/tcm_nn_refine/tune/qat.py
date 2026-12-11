#!/usr/bin/env python3
"""
Quantisation-aware fine-tune of the renderer section against the evaluator's SegNet and the size of
the coded section.

The evaluator's SegNet sees the last frame of every pair after a bilinear resize to 384x512, and
dz_dither.py builds that frame so that the resize gives back the renderer's output (to 0.004 grey
levels).  So SegNet's input is the renderer's output, and the number of wrong pixels is a function
of the renderer's weights that can be followed with gradients: no detour through the 874x1164 frame.

The weights stay what the section codes: integers times one float16 step per tensor.  A float copy
of the integers is trained, rounded in the forward pass (straight-through gradient), with the loss

    100 * mean sigmoid(-margin / temp)  +  lam * 25 / 37,545,489 / 8 * bits

margin = logit of the ground-truth class - best other logit (so the first term follows the share of
wrong pixels, the evaluator's 100 * segnet_dist), bits = code length of the integers under the
Gaussian weight coder of dz_render.py with its running statistics frozen (they are read again from
the coder every --refresh steps).  Both terms are in units of the challenge score.

PoseNet is not part of the loss.  It reads both frames of a pair, and the first one is a warp of
the second by the carrier section, which has to be tuned again for the new renderer afterwards
(tune/rt4.py, tune/rx.py).

    python qat.py [--src renderer.bin | archive.zip] [--tok tok.u8] [--gt G.npy] [--out prefix] ...
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import time
from math import isqrt

import numpy as np
import torch
from torch.func import functional_call

REPO = os.environ.get('REPO', '/content/w')
SUB = os.environ.get('SUB', REPO + '/submissions/tcm_nn_refine')
D = os.environ.get('D', '/content/d')
sys.path.insert(0, SUB)
sys.path.insert(0, REPO)
import dz_render  # noqa: E402
import recode_renderer  # noqa: E402
import rf_format  # noqa: E402
from dz_bitcoder import Decoder  # noqa: E402
from modules import DistortionNet, posenet_sd_path, segnet_sd_path  # noqa: E402

H, W = 384, 512
PER_BIT = 25 / 37545489 / 8              # score per bit of archive
PER_PIXEL = 100 / (H * W)                # score per wrong pixel of one frame, times the number of frames


def log(*a):
    print(*a, flush=True)


def load_section(blob):
    """renderer section -> (dims, shapes, steps float32, integer weights)"""
    width, hk, fdim, nd = struct.unpack_from('<BBBB', blob)
    gauss, nd = nd & dz_render.GAUSS, nd & dz_render.GAUSS - 1
    dil = tuple(blob[4:4 + nd])
    shapes = dz_render.shapes_of(dz_render.Renderer(width, dil, fdim, head_kernel=hk))
    o = 4 + nd
    steps = np.frombuffer(blob[o:o + 2 * len(shapes)], dtype='<f2').astype(np.float32)
    q = (dz_render._gauss_pass if gauss else dz_render._pass)(Decoder(blob[o + 2 * len(shapes):]), shapes, None)
    return (width, hk, fdim, dil), shapes, steps, q


def build_section(dims, shapes, steps, q):
    """integer weights -> renderer section (Gaussian coder), decoded again and compared"""
    width, hk, fdim, dil = dims
    head = struct.pack('<BBBB', width, hk, fdim, len(dil) | dz_render.GAUSS) + bytes(dil) + steps.astype('<f2').tobytes()
    enc = recode_renderer.Encoder()
    dz_render._gauss_pass(enc, shapes, q)
    out = head + enc.finish()
    _, _, steps2, back = load_section(out)
    if not np.array_equal(steps2, steps) or not all(np.array_equal(q[n], back[n]) for n, _ in shapes):
        raise RuntimeError('renderer section does not survive the round trip')
    return out


def coder_stats(shapes, q):
    """mean and standard deviation (in integer units) the weight coder uses for every weight"""
    rec = []
    real = dz_render._gauss

    def spy(c, v, mu, var):
        rec.append((mu, max(isqrt(var), 64)))
        return v
    dz_render._gauss = spy
    try:
        dz_render._gauss_pass(None, shapes, q)
    finally:
        dz_render._gauss = real
    mu, sig, o = {}, {}, 0
    for name, shape in sorted(shapes, key=dz_render._rank):
        n = int(np.prod(shape))
        a = np.array(rec[o:o + n], dtype=np.float64) / 256.0
        mu[name], sig[name] = a[:, 0].reshape(shape), a[:, 1].reshape(shape)
        o += n
    return mu, sig


def code_bits(x, mu, sig):
    """code length in bits of integer-valued x under the discretised Gaussian (float64 tensors)"""
    r = 1 / math.sqrt(2)
    p = 0.5 * (torch.erf((x + 0.5 - mu) / sig * r) - torch.erf((x - 0.5 - mu) / sig * r))
    z = (x - mu) / sig
    far = 0.5 * z * z / math.log(2) + torch.log2(sig) + 0.5 * math.log2(2 * math.pi)
    return torch.where(p > 1e-9, -torch.log2(p.clamp_min(1e-12)), far)


def margin(lg, gt):
    true = lg.gather(1, gt[:, None])[:, 0]
    other = lg.scatter(1, gt[:, None], float('-inf')).amax(1)
    return true - other


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=D + '/renderer.bin', help='renderer section, or an archive.zip')
    ap.add_argument('--tok', default=D + '/tok.u8', help='decoded token maps, 600x384x512 uint8')
    ap.add_argument('--gt', default=D + '/G.npy', help="SegNet's classes on the original video, 600x384x512 uint8")
    ap.add_argument('--out', default=D + '/qat')
    ap.add_argument('--init', default='', help='npz of an earlier run (integers and steps) to start from')
    ap.add_argument('--stride', type=int, default=1, help='use every n-th frame only (tests)')
    ap.add_argument('--epochs', type=float, default=10)
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=0.01, help='Adam step, in units of the integers')
    ap.add_argument('--temp', type=float, default=0.2, help='margin scale of the soft count of wrong pixels')
    ap.add_argument('--temp-end', type=float, default=0.0, help='if set: temp goes there geometrically')
    ap.add_argument('--loss', default='sig', choices=('sig', 'hinge'))
    ap.add_argument('--lam', type=float, default=1.0, help='weight of the size term (1 = challenge units)')
    ap.add_argument('--refresh', type=int, default=50)
    ap.add_argument('--evals', type=float, default=1.0, help='evaluations per epoch')
    ap.add_argument('--scale', default='', help='coarser steps to start from, e.g. pw.weight=1.41,head.weight=1.2')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default=os.environ.get('DEV', 'cuda' if torch.cuda.is_available() else 'mps'))
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(a.seed)

    blob = open(a.src, 'rb').read()
    if blob[:2] == b'PK':
        blob = rf_format.unpack(rf_format.read_archive(a.src))['renderer']
    dims, shapes, steps, q = load_section(blob)
    names = [n for n, _ in shapes]
    if a.init:
        z = np.load(a.init)
        steps = z['steps'].astype(np.float32)
        q = {n: z[n].astype(np.int64) for n in names}
    for item in filter(None, a.scale.split(',')):
        kind, f = item.split('=')
        for i, n in enumerate(names):
            if dz_render._kind(n) == kind:
                new = np.float32(np.float16(steps[i] * float(f)))
                q[n] = np.rint(q[n] * (steps[i] / new)).astype(np.int64)
                steps[i] = new
    model = dz_render.Renderer(dims[0], dims[3], dims[2], head_kernel=dims[1]).eval().to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    net = DistortionNet().eval().to(dev)
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, dev)
    segnet = net.segnet
    for p in segnet.parameters():
        p.requires_grad_(False)

    tok = torch.from_numpy(np.fromfile(a.tok, np.uint8).reshape(-1, H, W))
    G = torch.from_numpy(np.load(a.gt))
    frames = np.arange(0, min(len(tok), len(G)), a.stride)
    nf = len(frames)
    step = {n: torch.tensor(float(steps[i]), device=dev) for i, n in enumerate(names)}
    x = {n: torch.tensor(q[n], dtype=torch.float32, device=dev, requires_grad=True) for n in names}
    q0 = {n: q[n].copy() for n in names}

    def integers():
        return {n: x[n].detach().round().cpu().numpy().astype(np.int64) for n in names}

    def weights(xq):
        return {n: xq[n] * step[n] for n in names}

    def batch(idx):
        idx = torch.as_tensor(idx)
        return tok[idx].to(dev).long(), G[idx].to(dev).long(), idx.to(dev)

    edges = torch.tensor([-1e9, -4, -2, -1, -.5, -.25, -.1, -.05, -.02, 0, .02, .05, .1, .25, .5, 1, 2, 4, 1e9])

    @torch.inference_mode()
    def evaluate(hist=False):
        w = weights({n: x[n].round() for n in names})
        err = np.zeros(nf, np.int64)
        cnt = torch.zeros(len(edges) - 1, dtype=torch.long)
        for s in range(0, nf, 8):
            t, g, idx = batch(frames[s:s + 8])
            mg = margin(segnet(functional_call(model, w, (t, idx))), g)
            err[s:s + 8] = (mg < 0).flatten(1).sum(1).cpu().numpy()
            if hist:
                cnt += torch.bucketize(mg.flatten().cpu(), edges[1:-1], right=True).bincount(minlength=len(cnt))
        if hist:
            log('margins: ' + ', '.join('<%g: %d' % (float(e), c) for e, c in zip(edges[1:], cnt.tolist())))
        return err

    def report(tag, t0, hist=False):
        qi = integers()
        sec = build_section(dims, shapes, steps, qi)
        err = evaluate(hist)
        j = PER_PIXEL * err.sum() / nf + 25 * len(sec) / 37545489
        moved = sum(int((qi[n] != q0[n]).sum()) for n in names)
        log('%s  wrong pixels %d (%.2f/frame)  section %d B  seg+size %.6f  integers changed %d  [%.0f s]'
            % (tag, err.sum(), err.mean(), len(sec), j, moved, time.time() - t0))
        return j, sec, qi, err

    t0 = time.time()
    best = report('start', t0, True)
    j0 = best[0]
    mu = sig = None
    opt = torch.optim.Adam(list(x.values()), lr=a.lr, eps=1e-12)
    per_epoch = math.ceil(nf / a.bs)
    total = int(round(a.epochs * per_epoch))
    every = max(1, int(round(per_epoch / a.evals)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i, total) / max(total, 1))))
    order = np.empty(0, np.int64)
    acc = np.zeros(4)
    for it in range(total):
        if it % a.refresh == 0:
            m, s = coder_stats(shapes, integers())
            mu = {n: torch.from_numpy(m[n]) for n in names}
            sig = {n: torch.from_numpy(s[n]) for n in names}
        if len(order) < a.bs:
            order = np.concatenate([order, rng.permutation(frames)])
        idx, order = order[:a.bs], order[a.bs:]
        t, g, ix = batch(np.sort(idx))
        xq = {n: x[n] + (x[n].round() - x[n]).detach() for n in names}
        mg = margin(segnet(functional_call(model, weights(xq), (t, ix))), g)
        temp = a.temp * (a.temp_end / a.temp) ** (it / total) if a.temp_end else a.temp
        seg = (torch.sigmoid(-mg / temp) if a.loss == 'sig' else torch.relu(1 - mg / temp)).mean()
        bits = sum(code_bits(xq[n].cpu().double(), mu[n], sig[n]).sum() for n in names)
        loss = 100 * seg + a.lam * PER_BIT * bits.float().to(dev)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        acc += (1, 100 * float(seg.detach()), float((mg.detach() < 0).float().sum()) / len(idx), float(bits.detach()) / 8)
        if (it + 1) % every == 0 or it + 1 == total:
            tag = 'step %d/%d  train: soft %.5f, %.2f wrong/frame, %.0f B |' % (it + 1, total, acc[1] / acc[0], acc[2] / acc[0], acc[3] / acc[0])
            acc[:] = 0
            cur = report(tag, t0, it + 1 == total)
            np.savez(a.out + '.last.npz', steps=steps, err=cur[3], **cur[2])
            if cur[0] < best[0]:
                best = cur
                open(a.out + '.renderer.bin', 'wb').write(cur[1])
                np.savez(a.out + '.npz', steps=steps, err=cur[3], **cur[2])
    log('best seg+size %.6f (start %.6f, gain %.6f); section %d B, wrong pixels %d'
        % (best[0], j0, j0 - best[0], len(best[1]), best[3].sum()))


if __name__ == '__main__':
    main()
