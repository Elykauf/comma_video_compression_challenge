"""Closed-loop kit: evaluator ground truth + the submission's render path, same batch layout as
inflate (render batches of 8) and evaluate.py (net batches of 16)."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.environ.get('REPO', '/content/w')
SUB = os.environ.get('SUB', REPO + '/submissions/tcm_nn_refine')
D = os.environ.get('D', '/content/d')
NF = int(os.environ.get('NF', '600'))
sys.path.insert(0, SUB)
sys.path.insert(0, REPO)
import dz_dither  # noqa: E402
import dz_motion  # noqa: E402
import dz_render  # noqa: E402
import frame_utils  # noqa: E402
from modules import DistortionNet, posenet_sd_path, segnet_sd_path  # noqa: E402

H, W = 384, 512
dev = torch.device(os.environ.get('DEV', 'cuda' if torch.cuda.is_available() else 'mps'))


def log(*a):
    print(*a, flush=True)


class Kit:
    def __init__(self):
        self.renderer = dz_render.decode(open(D + '/renderer.bin', 'rb').read()).eval().to(dev)
        self.knobs = torch.as_tensor(dz_motion.decode_blob(open(D + '/carrier.bin', 'rb').read())).to(dev)
        self.dither = dz_dither.Dither(dev)
        self.net = DistortionNet().eval().to(dev)
        self.net.load_state_dicts(posenet_sd_path, segnet_sd_path, dev)
        for p in self.net.parameters():
            p.requires_grad_(False)
        for p in self.renderer.parameters():
            p.requires_grad_(False)

    def render(self, tok, s, tok_s=None, knobs=None):
        """tok (B,384,512) long on dev, frames s..s+B-1 -> slave, master uint8 (B,3,874,1164).
        tok_s: token maps used for the slave warp masks (default tok); knobs: (B,9) override."""
        e = s + tok.shape[0]
        tok_s = tok if tok_s is None else tok_s
        kn = self.knobs[s:e] if knobs is None else knobs
        sem = self.renderer(tok, torch.arange(s, e, device=dev))
        master = self.dither.full(sem).float()
        seen = F.interpolate(master, size=(H, W), mode='bilinear')
        if dev.type == 'mps':
            tgt = dz_motion.slave(seen.cpu(), tok_s.cpu(), kn.cpu()).to(dev)
        else:
            tgt = dz_motion.slave(seen, tok_s, kn)
        return self.dither.full(tgt), master.to(torch.uint8)

    def nets(self, slave, master):
        x = torch.stack([slave, master], 1).permute(0, 1, 3, 4, 2)
        p_in, s_in = self.net.preprocess_input(x)
        return self.net.segnet(s_in), self.net.posenet(p_in)['pose'][:, :6]

    @torch.inference_mode()
    def ground_truth(self):
        names = [l.strip() for l in open(REPO + '/public_test_video_names.txt') if l.strip()]
        cls = frame_utils.DaliVideoDataset if dev.type == 'cuda' else frame_utils.AVVideoDataset
        ds = cls(names, data_dir=Path(REPO) / 'videos', batch_size=16, device=dev, num_threads=2, seed=1234,
                 prefetch_queue_depth=4)
        ds.prepare_data()
        G = np.empty((NF, H, W), np.uint8)
        GM = np.empty((NF, H, W), np.float16)
        GP = np.empty((NF, 6), np.float32)
        i = 0
        for _, _, b in torch.utils.data.DataLoader(ds, batch_size=None, num_workers=0):
            b = b.to(dev)
            p_in, s_in = self.net.preprocess_input(b)
            lg = self.net.segnet(s_in)
            po = self.net.posenet(p_in)['pose'][:, :6]
            top = lg.topk(2, 1).values
            n = min(b.shape[0], NF - i)
            G[i:i + n] = lg.argmax(1)[:n].to(torch.uint8).cpu().numpy()
            GM[i:i + n] = (top[:, 0] - top[:, 1])[:n].float().cpu().numpy()
            GP[i:i + n] = po[:n].float().cpu().numpy()
            i += n
            if i >= NF:
                break
        return G, GM, GP

    @torch.inference_mode()
    def run(self, tok, G, GP, frames=None, want_def=False, tok_r=None, tok_s=None):
        """Render token maps and score them like evaluate.py.
        tok: (n,384,512) uint8 for frames `frames` (default 0..n-1, must be whole aligned batches of 8).
        returns R (argmax), per-frame error counts, per-pair pose distortion, optional deficit map
        (logit of predicted class - logit of ground-truth class, 0 where they agree)."""
        n = tok.shape[0]
        frames = np.arange(n) if frames is None else np.asarray(frames)
        R = np.empty((n, H, W), np.uint8)
        DF = np.zeros((n, H, W), np.float16) if want_def else None
        pd = np.empty(n, np.float64)
        for a in range(0, n, 16):
            sl, ma = [], []
            for b in range(a, min(a + 16, n), 8):
                f0 = int(frames[b])
                up = lambda a: torch.from_numpy(np.ascontiguousarray(a[b:b + 8])).long().to(dev)
                s, m = self.render(up(tok if tok_r is None else tok_r), f0, up(tok if tok_s is None else tok_s))
                sl.append(s)
                ma.append(m)
            lg, po = self.nets(torch.cat(sl), torch.cat(ma))
            e = min(a + 16, n)
            idx = frames[a:e]
            g = torch.from_numpy(G[idx]).long().to(dev)
            pr = lg.argmax(1)
            R[a:e] = pr.to(torch.uint8).cpu().numpy()
            gp = torch.from_numpy(GP[idx]).to(dev)
            pd[a:e] = (po - gp).pow(2).mean(1).cpu().double().numpy()
            if want_def:
                d = lg.gather(1, pr[:, None]) - lg.gather(1, g[:, None])
                DF[a:e] = d[:, 0].float().cpu().numpy()
        err = (R != G[frames]).reshape(n, -1).sum(1)
        return R, err, pd, DF


def score(err_total, pose_mean, nbytes, n=600):
    seg = err_total / (n * H * W)
    return 100 * seg + (10 * pose_mean) ** 0.5 + 25 * nbytes / 37545489


def clusters(mask):
    """8-connected components of a 2D bool mask -> list of lists of (y, x)."""
    ys, xs = np.nonzero(mask)
    S = set(zip(ys.tolist(), xs.tolist()))
    out = []
    while S:
        st = [S.pop()]
        comp = []
        while st:
            y, x = st.pop()
            comp.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    q = (y + dy, x + dx)
                    if q in S:
                        S.remove(q)
                        st.append(q)
        out.append(comp)
    return out


def load_tokens():
    return np.fromfile(D + '/tok.u8', np.uint8).reshape(-1, H, W)[:NF].copy()
