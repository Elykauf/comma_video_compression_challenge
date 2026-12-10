"""
CPU port of PR #158's E21 token codec (e21_codec.py): sequential encoder and decoder.

The NN trajectory is integer-exact, so a CPU run produces / consumes the same stream as the
CUDA original.  Only the launch plumbing differs: no CUDA graphs, streams or events, and the
fp16 GEMM helper is replaced by an fp32 one (operands are integers |v| <= 127 and partial sums
stay below 2^24, so the result is the same).  Model, sampling, schedule, bookkeeping and the
row-vs-full-frame self-check are e21_codec's.

Slow (decoding takes about 42 s per map on an Apple M4 Pro, i.e. about 7 hours for the 600
maps): meant for checking an archive without a GPU, not for the 30-minute official run.

    python cpu_codec.py enc --tokens tokens.u8 --out enc.tcm [--frames N]
    python cpu_codec.py dec --stream enc.tcm --out dec.u8 [--frames N]
env: TCM_LIB = compiled tcm_row (see inflate.sh)
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nn_fast as NF          # noqa: E402
import nn_row as NR           # noqa: E402
import e21_codec as E         # noqa: E402

H, W, NCLS = E.H, E.W, E.NCLS
_p, _ok = E._p, E._ok


def _bmm16_cpu(a, b):
    return torch.bmm(a.to(torch.float32), b.to(torch.float32))


class CpuTraj(E.Traj):
    """e21_codec.Traj with the training step run inline instead of on a CUDA stream."""

    def train_launch(self, fr, y0):
        m = self.m
        tin, cin, tgt, wt = self.batch(fr, y0)
        if m.adam_bc or m.sr_update:
            raise NotImplementedError
        m._sync_step()
        if not m._flat_ok():
            m._flatten()
        self.ce = m._body(tin, cin, tgt, wt)
        m.step += 1
        m._step_seen = m.step


def _setup():
    NF._bmm16 = _bmm16_cpu
    return E.load_lib()


def load_params(path=None):
    path = path or os.path.join(HERE, 'encoder_params.txt')
    return open(path).read().replace('\n', ' ').strip().encode()


def encode_tokens(tok_all, frames=0, params=None, log_path=None, verbose=True, every=25):
    """(n, 384, 512) uint8 class maps -> token stream bytes."""
    lib = _setup()
    NFR = frames or tok_all.shape[0]
    X = lib.tcm_open_encode(NFR, 1, params or load_params())
    if not X:
        raise SystemExit('tcm_open_encode failed')
    tr = CpuTraj('cpu', NFR)
    m = tr.m
    log = open(log_path, 'w') if log_path else None
    cbufs = [np.empty((H, W), np.uint8) for _ in range(5)]
    bits = np.empty((H, W), np.int16)
    probs = np.empty((H, W, NCLS), np.int16)
    total = 0
    T0 = time.time()
    for t in range(NFR):
        tt = time.time()
        mp = np.array(tok_all[t], dtype=np.uint8, order='C')
        _ok(lib.tcm_encode_prepare(X, _p(mp), _p(probs, ctypes.c_int16)), f'encode_prepare {t}')
        _ok(lib.tcm_get_context(X, *[_p(b) for b in cbufs]), f'get_context {t}')
        tr.put_cm(t, np.stack(cbufs[2:5]))
        tin = tr.frame_tin(t)
        wl = tr.snapshot()
        with torch.no_grad():
            _, q8 = NR.full_forward_q8(m, tin[None], tr.oh(torch.from_numpy(mp))[None], wl)
        probs[:] = q8.cpu().numpy()
        for y in range(H):
            _ok(lib.tcm_encode_row(X, _p(mp[y])), f'encode_row {t} {y}')
        _ok(lib.tcm_finish_map(X), f'finish_map {t}')
        _ok(lib.tcm_get_bits(X, _p(bits, ctypes.c_int16)), f'get_bits {t}')
        total += int(bits.astype(np.int64).sum())
        tr.put_frame(t, mp, bits)
        for fr, y0 in tr.plan(t):
            tr.train_launch(fr, y0)
        loss, nk = tr.frame_end({})
        if log:
            log.write(json.dumps({'t': t, 'q8': hashlib.sha256(probs.tobytes()).hexdigest()[:16],
                                  'state': tr.state_hash(), 'loss': round(loss, 5), 'nkchg': nk,
                                  'sec': round(time.time() - tt, 3)}) + '\n')
            log.flush()
        if verbose and (t % every == 0 or t == NFR - 1):
            print(f'[enc-cpu] {t:4d} loss {loss:.3f} nk {nk} | {time.time() - T0:6.0f}s', flush=True)
    _ok(lib.tcm_finish_stream(X), 'finish_stream')
    sp, sl = ctypes.POINTER(ctypes.c_uint8)(), ctypes.c_size_t()
    _ok(lib.tcm_get_stream(X, ctypes.byref(sp), ctypes.byref(sl)), 'get_stream')
    data = ctypes.string_at(sp, sl.value)
    lib.tcm_close(X)
    if verbose:
        print(f'[enc-cpu] {NFR} maps -> {len(data):,} bytes in {time.time() - T0:.0f}s', flush=True)
    return data


def decode_stream(data, frames=0, log_path=None, ref_path=None, verbose=True, every=25, progress=None):
    """Token stream -> (n, 384, 512) uint8 class maps; same contract as e21_codec.decode_stream."""
    lib = _setup()
    buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
    X = lib.tcm_open(buf, len(data), 0, H, W, 1)
    if not X:
        raise SystemExit('tcm_open failed')
    NFR = lib.tcm_get_nmaps(X)
    if frames:
        NFR = min(NFR, frames)
    tr = CpuTraj('cpu', NFR)
    m = tr.m
    ri = NR.RowInfer(m, stream=None)
    ref = [json.loads(line) for line in open(ref_path)] if ref_path else None
    log = open(log_path, 'w') if log_path else None
    cbufs = [np.empty((H, W), np.uint8) for _ in range(5)]
    bits = np.empty((H, W), np.int16)
    mp = np.empty((H, W), np.uint8)
    maps = np.empty((NFR, H, W), np.uint8)
    q8f = np.empty((H, W, NCLS), np.int16)
    tok_pin = ri.tok_pin.numpy()
    q8_pin = ri.q8_pin.numpy()
    q8_ptr = _p(q8_pin, ctypes.c_int16)
    tok_ptr = _p(tok_pin)
    T0 = time.time()
    for t in range(NFR):
        tt = time.time()
        _ok(lib.tcm_get_context(X, *[_p(b) for b in cbufs]), f'get_context {t}')
        tr.put_cm(t, np.stack(cbufs[2:5]))
        tin = tr.frame_tin(t)
        wl = tr.snapshot()
        side = NR.side_model(m)
        with torch.no_grad():
            ri.begin_frame(tin[None], wl, obs_side=side)
        for y in range(H):
            ri.run_row(y)
            ri.wait()
            _ok(lib.tcm_set_nn_probs(X, q8_ptr), f'set_nn_probs {t} {y}')
            _ok(lib.tcm_decode_row(X), f'decode_row {t} {y}')
            _ok(lib.tcm_get_row(X, y, tok_ptr), f'get_row {t} {y}')
            q8f[y] = q8_pin
            mp[y] = tok_pin
        _ok(lib.tcm_finish_map(X), f'finish_map {t}')
        _ok(lib.tcm_get_bits(X, _p(bits, ctypes.c_int16)), f'get_bits {t}')
        maps[t] = mp
        tr.put_frame(t, mp, bits)
        with torch.no_grad():
            q8full = ri.vertical_obs_q8(side, tr.oh(tr.tok[t])[None], wl)
        side._flush_obs()
        ri.check_bad()
        q8full = q8full.cpu().numpy()
        if not np.array_equal(q8full, q8f):
            raise RuntimeError(f'frame {t}: row Q8 != full-frame Q8 ({int((q8full != q8f).sum())} differ)')
        for fr, y0 in tr.plan(t):
            tr.train_launch(fr, y0)
        loss, nk = tr.frame_end(side.obs)
        if log or ref is not None:
            rec = {'t': t, 'q8': hashlib.sha256(q8f.tobytes()).hexdigest()[:16], 'state': tr.state_hash(),
                   'loss': round(loss, 5), 'nkchg': nk, 'sec': round(time.time() - tt, 3)}
            if log:
                log.write(json.dumps(rec) + '\n')
                log.flush()
            if ref is not None and (ref[t]['q8'] != rec['q8'] or ref[t]['state'] != rec['state']):
                raise RuntimeError(f'frame {t}: desync vs encoder log')
        if progress is not None:
            progress(t, maps)
        if verbose and (t % every == 0 or t == NFR - 1):
            print(f'[dec-cpu] {t:4d} loss {loss:.3f} nk {nk} | {time.time() - T0:6.0f}s', flush=True)
    lib.tcm_close(X)
    if verbose:
        print(f'[dec-cpu] {NFR} maps in {time.time() - T0:.0f}s', flush=True)
    return maps


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['enc', 'dec'])
    ap.add_argument('--tokens')
    ap.add_argument('--stream')
    ap.add_argument('--out', required=True)
    ap.add_argument('--params')
    ap.add_argument('--frames', type=int, default=0)
    ap.add_argument('--log')
    ap.add_argument('--ref')
    a = ap.parse_args()
    if a.cmd == 'enc':
        tok = np.memmap(a.tokens, dtype=np.uint8, mode='r').reshape(-1, H, W)
        data = encode_tokens(tok, a.frames, load_params(a.params) if a.params else None, log_path=a.log)
        open(a.out, 'wb').write(data)
    else:
        decode_stream(open(a.stream, 'rb').read(), a.frames, log_path=a.log, ref_path=a.ref).tofile(a.out)
