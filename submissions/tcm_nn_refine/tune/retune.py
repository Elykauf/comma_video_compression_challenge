"""Knob re-tune on the integer lattice: per pair, minimise the PoseNet distortion against the
evaluator's ground truth, with the submission's exact render path for the final check."""
import numpy as np
import torch
import torch.nn.functional as F

import kit as K
from kit import H, W, dev, log
import dz_motion
from dz_bitcoder import Decoder, Models, put_int, PROB_BITS
from frame_utils import rgb_to_yuv6

NK = len(dz_motion.KNOBS)


# ---------------------------------------------------------------- carrier (de)serialisation
def carrier_parts(blob, full=False):
    N, tz_step, step = dz_motion.HEAD.unpack_from(blob)
    pos = dz_motion.HEAD.size
    rho = list(blob[pos:pos + NK])
    pos += NK
    mult = [dz_motion.STEP_ONE] * NK
    if N & dz_motion.PER_KNOB:
        mult = list(blob[pos:pos + NK])
        pos += NK
    if N & dz_motion.PATCH:
        pos += 2
    N &= dz_motion.PATCH - 1
    q = np.zeros((N, NK), dtype=np.int64)
    dz_motion._knob_pass(Decoder(blob[pos:]), Models(), q, rho, False)
    if full:
        return q, np.float32(tz_step), np.float32(step), rho, mult
    return q, np.float32(tz_step), np.float32(step), rho


def scales(tz_step, step, mult=None):
    """per-knob float32 scale, the same arithmetic as dz_motion.decode_blob"""
    mult = [dz_motion.STEP_ONE] * NK if mult is None else mult
    return np.array([np.float32(step if k else tz_step) * np.float32(mult[k] / dz_motion.STEP_ONE) for k in range(NK)],
                    dtype=np.float32)


def knobs_of(q, tz_step, step, mult=None):
    return np.asarray(q).astype(np.float32) * scales(tz_step, step, mult)


class Encoder:
    """Range encoder matching dz_bitcoder.Decoder (LZMA-style carry handling, 4-byte decoder preload)."""

    def __init__(self):
        self.low = 0
        self.range = 0xFFFFFFFF
        self.out = bytearray()
        self.cache = 0
        self.cache_size = 1

    def _shift_low(self):
        if self.low < 0xFF000000 or self.low >= (1 << 32):
            carry = self.low >> 32
            temp = self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (self.low >> 24) & 0xFF
        self.cache_size += 1
        self.low = (self.low & 0x00FFFFFF) << 8

    def encode(self, model, bit):
        bound = (self.range >> PROB_BITS) * model.p0()
        if bit:
            self.low += bound
            self.range -= bound
        else:
            self.range = bound
        model.update(bit)
        while self.range < 1 << 24:
            self.range = self.range << 8 & 0xFFFFFFFF
            self._shift_low()

    def finish(self):
        for _ in range(5):
            self._shift_low()
        return bytes(self.out[1:])


def encode_carrier(q, tz_step, step, rho, mult=None, patch=None, psteps=(4, 16)):
    """patch: (N, dz_motion.NP) integers (all-zero rows carry no patch); psteps: flow and luma step bytes"""
    q = np.asarray(q, dtype=np.int64)
    n = q.shape[0]
    flags = 0
    head = bytes(rho)
    if mult is not None and list(mult) != [dz_motion.STEP_ONE] * NK:
        flags |= dz_motion.PER_KNOB
        head += bytes(mult)
    if patch is not None and np.any(patch):
        patch = np.asarray(patch, dtype=np.int64)
        assert patch.shape == (n, dz_motion.NP)
        flags |= dz_motion.PATCH
        head += bytes(psteps)
    else:
        patch = None
    head = dz_motion.HEAD.pack(n | flags, float(tz_step), float(step)) + head
    enc = Encoder()
    models = Models()
    dz_motion._knob_pass(enc, models, q.copy(), rho, True)
    if patch is not None:
        dz_motion._patch_pass(enc, models, patch.copy(), True)
    body = enc.finish()

    def ok(b):
        dec, m = Decoder(b), Models()
        q2 = np.zeros_like(q)
        dz_motion._knob_pass(dec, m, q2, rho, False)
        if not np.array_equal(q2, q):
            return False
        if patch is None:
            return True
        p2 = np.zeros_like(patch)
        try:
            dz_motion._patch_pass(dec, m, p2, False)
        except IndexError:
            return False
        return np.array_equal(p2, patch)

    assert ok(body)
    while body and ok(body[:-1]):
        body = body[:-1]
    return head + body


def patch_bits(patch):
    """ideal code length of the patch pass (fresh models)"""
    c = _Count()
    dz_motion._patch_pass(c, Models(), np.asarray(patch, dtype=np.int64).copy(), True)
    return c.bits


def best_rho(q, rho):
    """per-knob predictor numerators (coordinate descent on the ideal code length)"""
    rho = list(rho)
    best = carrier_bits(q, rho)
    for k in range(NK):
        for r in dz_motion.RHO_NUM:
            if r != rho[k]:
                t = rho[:k] + [r] + rho[k + 1:]
                b = carrier_bits(q, t)
                if b < best:
                    best, rho = b, t
    return rho, best


class _Count:
    """Ideal code length with the decoder's adaptive models."""

    def __init__(self):
        self.bits = 0.0

    def encode(self, model, bit):
        p0 = model.p0() / (1 << PROB_BITS)
        self.bits -= np.log2(p0 if not bit else 1.0 - p0)
        model.update(bit)


def carrier_bits(q, rho, per_pair=False):
    q = np.asarray(q, dtype=np.int64)
    c = _Count()
    models = Models()
    out = np.zeros(q.shape[0])
    for t in range(q.shape[0]):
        b0 = c.bits
        for k in range(NK):
            pred = rho[k] * (int(q[t - 1, k]) if t else 0) >> 2
            put_int(c, models, ('k', k), int(q[t, k]) - pred, True)
        out[t] = c.bits - b0
    return out if per_pair else c.bits


# ---------------------------------------------------------------- pose evaluation
class Tuner:
    def __init__(self, kit, tz_step, step):
        self.kit, self.tz_step, self.step = kit, tz_step, step
        self.scale = torch.tensor([float(tz_step)] + [float(step)] * (NK - 1), dtype=torch.float32)

    @torch.inference_mode()
    def prep(self, tok8, s):
        """tok8 (B,H,W) long on dev for frames s.. (inflate's batches of 8) -> seen float, master uint8"""
        sem = self.kit.renderer(tok8, torch.arange(s, s + tok8.shape[0], device=dev))
        master = self.kit.dither.full(sem)
        seen = F.interpolate(master.float(), size=(H, W), mode='bilinear')
        return seen, master

    def _kn(self, Q):
        # same float32 products as dz_motion.decode_blob
        return torch.from_numpy(knobs_of(Q, self.tz_step, self.step))

    def _slave(self, seen, tok, kn):
        if dev.type == 'mps':
            return dz_motion.slave(seen.cpu(), tok.cpu(), kn).to(dev)
        return dz_motion.slave(seen, tok, kn.to(dev))

    @torch.inference_mode()
    def pose_fast(self, seen, tok, Q):
        """seen (3,H,W), tok (H,W), Q (C,9) ints -> (C,6) pose with the slave's dither skipped."""
        C = Q.shape[0]
        A = seen[None].expand(C, -1, -1, -1)
        tgt = self._slave(A, tok[None].expand(C, -1, -1), self._kn(Q)).clamp(0.0, 255.0)
        y = rgb_to_yuv6(torch.stack([tgt, A], 1).reshape(2 * C, 3, H, W)).reshape(C, 12, H // 2, W // 2)
        return self.kit.net.posenet(y)['pose'][:, :6].float().cpu().double().numpy()

    @torch.inference_mode()
    def pose_exact(self, seen, master, tok, Q):
        C = Q.shape[0]
        A = seen[None].expand(C, -1, -1, -1)
        tgt = self._slave(A, tok[None].expand(C, -1, -1), self._kn(Q))
        sl = self.kit.dither.full(tgt)
        x = torch.stack([sl, master[None].expand(C, -1, -1, -1)], 1).float()
        return self.kit.net.posenet(self.kit.net.posenet.preprocess_input(x))['pose'][:, :6].float().cpu().double().numpy()

    # ------------------------------------------------------------ lattice search for one pair
    def tune(self, seen, master, tok, q0, gp, rounds=6, trust=6.0, topk=24, exact_top=6, verbose=False):
        gp = np.asarray(gp, dtype=np.float64)
        f = lambda Q: self.pose_fast(seen, tok, np.atleast_2d(Q)) - gp
        e = lambda r: (r * r).mean(-1)
        q = np.asarray(q0, dtype=np.int64).copy()
        r = f(q)[0]
        best = e(r)
        eye = np.eye(NK, dtype=np.int64)
        J = None
        for it in range(rounds):
            P = f(np.concatenate([q + eye, q - eye]))
            J = ((P[:NK] - P[NK:]) / 2.0).T                       # 6 x 9, per lattice step
            # also use the +-1 probes themselves as candidates
            cand_e = e(P)
            # damped least-norm step
            d0 = -J.T @ np.linalg.solve(J @ J.T + 1e-12 * np.eye(6), r)
            m = np.abs(d0).max()
            if m > trust:
                d0 *= trust / m
            # null-space lattice candidates
            _, _, Vt = np.linalg.svd(J)
            Nz = Vt[6:].T                                         # 9 x 3
            g = np.linspace(-1.5, 1.5, 13)
            Z = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
            D = np.unique(np.rint(d0[None] + Z @ Nz.T).astype(np.int64), axis=0)
            pred = e(r[None] + D @ J.T)
            D = D[np.argsort(pred)[:topk]]
            R2 = f(q + D)
            e2 = e(R2)
            j = int(e2.argmin())
            k = int(cand_e.argmin())
            cq, cr, ce = (q + D[j], R2[j], e2[j]) if e2[j] <= cand_e[k] else (
                (q + eye[k], P[k], cand_e[k]) if k < NK else (q - eye[k - NK], P[k], cand_e[k]))
            if verbose:
                log(f'   it{it} best {best:.3e} -> {ce:.3e} |d0|max {m:.2f}')
            if ce < best * 0.999:
                q, r, best = cq, cr, ce
            else:
                break
        # exact polish: the best few fast candidates around q, judged by the real pipeline
        P = f(np.concatenate([q + eye, q - eye]))
        J = ((P[:NK] - P[NK:]) / 2.0).T
        _, _, Vt = np.linalg.svd(J)
        Nz = Vt[6:].T
        g = np.linspace(-1.0, 1.0, 9)
        Z = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
        d0 = -J.T @ np.linalg.solve(J @ J.T + 1e-12 * np.eye(6), r)
        D = np.unique(np.concatenate([np.rint(d0[None] + Z @ Nz.T).astype(np.int64), np.zeros((1, NK), np.int64)]), axis=0)
        pred = e(r[None] + D @ J.T)
        D = D[np.argsort(pred)[:exact_top]]
        if not (D == 0).all(1).any():
            D = np.concatenate([D, np.zeros((1, NK), np.int64)])
        Rx = self.pose_exact(seen, master, tok, q + D) - gp
        ex = e(Rx)
        j = int(ex.argmin())
        return q + D[j], float(ex[j]), float(best)
