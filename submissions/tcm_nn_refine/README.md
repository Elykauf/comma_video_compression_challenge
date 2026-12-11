# tcm_nn_refine

PR #158 (`tcm_online_nn`) with four changes:

1. one more modelling stage in front of the arithmetic coder of the token stream ("the refine
   stage"): the same 600 token maps in 1,477 fewer bytes;
2. a second coding of the renderer's weights: the same weights in 170 fewer bytes;
3. the renderer's weights fine-tuned against the evaluator's SegNet, as the integers the archive
   stores: 13,498 wrong SegNet pixels instead of 14,010, for 50 more bytes;
4. a re-tuned pose carrier: 347 fewer bytes, and a PoseNet distortion of 4.0e-08 instead of
   7.8e-08.

The numbers of 3 and 4 were measured on a Colab T4.

The decoded token maps (sha256 `bb4e302a...ac40`) are #158's / #157's. The renderer is #157's
network with 4,508 of its 22,083 stored integers moved by one or two steps. Both frames of every
pair are therefore new: the second one, the only frame SegNet sees, because the renderer makes
it, and the first one because it is the second one warped by the carrier.

| | token stream | renderer | carrier | archive.zip |
|---|---|---|---|---|
| PR #158 | 96,928 B | 12,141 B | 4,248 B | 113,426 B |
| this directory | 95,451 B | 12,021 B | 3,901 B | 111,482 B |

archive.zip = 100 B zip container + 9 B header + renderer + carrier + token stream (one stored
member `p`, the layout of #158). See NOTICE.txt for what comes from which submission.

## the refine stage

#158 codes every binary decision of a token with the TCM model's final probability `pf`, which
already mixes in the output of the online-trained CNN. Here a second, small set of adaptive
integer mixers sits between that model and the arithmetic coder (`tcm_row/tcm_row.c`, the block
headed "refine stage"):

- Inputs, all in the stretch (logit) domain: `pf`; the CNN's probability for the decision at
  x, x-1, x+1 and x+2; two "hazard" terms that measure how the CNN's probability of the candidate
  changes along the row; and the TCM model's own intermediate predictions (its final mixers before
  they are averaged, its APM outputs, its first-layer mixers and its context predictions). That is
  108 inputs for the first decision of a pixel ("is the token the top candidate?") and 8 for the
  remaining ones.
- For the first decision, 8 mixers are averaged. Each one picks its weight set with a small
  context: the candidate and the position relative to the class boundary the CNN predicts, the
  quantised `pf` together with the CNN's verdict (its argmax, or its quantised probability), the
  candidate pair with the run length or with the CNN's surprise at the pixel above, or one of
  three selectors the TCM model computes anyway. The other decisions use one mixer with one
  weight set per decision.
- Weights are int64 (Q48), start as "pass `pf` through" and are trained online with the coded bit,
  the same way on both sides. Everything is integer; the scalar and the AVX2 code compute the same
  integers, so every build produces the same streams.
- The TCM model and the CNN never see the refined probability. All model updates, and the
  per-pixel code lengths the CNN is trained on, keep using `pf`, so the CNN's training trajectory
  is bit-identical to #158's.

One new bit in the 9-byte container header (`rf_format.py`, flag 4) marks a token stream that
uses the stage. An archive without it, i.e. PR #158's archive.zip, still decodes here with the
stage switched off.

## the renderer weights

The renderer is #157's network: 28 tensors with 22,083 weights, stored as integers with one
float16 step per tensor. #157 codes the integers with adaptive binary models whose context is the
tensor kind and a running average of the magnitudes in the row. `dz_render.py` now has a second
coder for the same integers (from `GAUSS` to `_gauss_pass`):

- Each weight is coded as a discretised Gaussian whose mean and variance are estimated from the
  weights decoded before it: a variance per tensor kind, scaled per row and per column of the
  tensor (in a convolution a row is an output channel, a column an input channel or a kernel
  tap), and a mean per column. An estimate that has seen few samples is shrunk towards the
  coarser one.
- Inside a block the order is depthwise kernel, norm, 1x1 convolution, so that the 1x1
  convolution can start its column scales from the energy of the depthwise kernels and its row
  scales from the norm gains, both decoded just before it.
- A value becomes a sequence of binary decisions with probabilities read off the Gaussian
  (centre value or not, sign, an exponential search for the range of the magnitude, a bisection
  inside it), for the range decoder #157 already uses. Everything is integer arithmetic,
  including the table of the Gaussian integral, so every machine computes the same
  probabilities.
- The coder has 21 constants (`_SHRINK`, `_SHRINK_VEC`, `_KIND_PRIOR`: shrinkage strengths and
  prior widths). They were chosen on #157's weights and were not changed for the fine-tuned
  ones. No other weights have been through the coder.

One bit of the section's dilation-count byte selects the coder, so #157's renderer section still
decodes. `recode_renderer.py` converts a section and decodes its own output before it writes
anything: 12,141 B -> 11,971 B for #157's section, with all 22,083 integers and the 28 steps
unchanged.

## the renderer fine-tune

The weights in archive.zip are not #157's any more. `tune/qat.py` trained the stored integers
against the evaluator's SegNet (quantisation-aware training):

- The evaluator's SegNet sees the second frame of a pair after a bilinear resize to 384x512, and
  `dz_dither.py` builds that frame so that the resize gives back the renderer's output (to 0.004
  grey levels). SegNet's input is therefore the renderer's output, and the number of wrong
  pixels is a function of the renderer's weights that gradients can follow, with no detour
  through the 874x1164 frame.
- The weights stay what the section codes: integers times one float16 step per tensor. A float
  copy of the integers is trained and rounded in the forward pass, and the gradient is passed
  straight through the rounding. The 28 steps are not touched.
- The loss is `100 * mean(sigmoid(-margin / temp)) + 25 / 37,545,489 / 8 * bits`, both terms in
  units of the score. `margin` is SegNet's logit for the ground-truth class minus its best
  other logit, so the first term is a soft count of the wrong pixels. `bits` is the code length
  of the integers under the coder of the previous section, with the coder's running statistics
  held fixed between refreshes (every 50 steps).
- Adam on batches of 4 frames, with a cosine learning rate that ends at zero and `temp`
  lowered geometrically during a run.
- PoseNet is not in the loss. It reads both frames of a pair, and the carrier has to be tuned
  again for new second frames in any case (next section).

Five runs on the Colab T4, each started from the integers of the one before:

| run | epochs | learning rate | temp | wrong pixels | section | time |
|---|---|---|---|---|---|---|
| #157's weights | | | | 14,007 | 11,971 B | |
| qa1 | 30 | 0.012 | 0.05 -> 0.005 | 14,388 | 12,020 B | 2,005 s |
| qa2 | 6 | 0.004 | 0.005 -> 0.002 | 14,143 | 12,020 B | 577 s |
| qa3 | 14 | 0.004 | 0.005 -> 0.002 | 13,796 | 12,021 B | 1,733 s |
| qa4 | 8 | 0.004 | 0.005 -> 0.002 | 13,610 | 12,020 B | 753 s |
| qa5 | 14 | 0.004 | 0.005 -> 0.002 | 13,499 | 12,021 B | 1,422 s |

An epoch is 150 steps; the learning rate is in units of the integers. "Wrong pixels" is
`qat.py`'s own count over the 600 frames, with the renderer's output fed straight to SegNet. The
evaluator's count, through the 874x1164 frame, is a few pixels off: 14,010 for #157's weights
and 13,498 for the final ones.

- qa1, with the larger steps, was above its starting point at every one of its 15 reports and
  ended at 14,388 wrong pixels, with 4,336 integers moved. qa2 went on from that end state. The
  gain came in the four runs with a third of the step and a sharper sigmoid, and in qa3, qa4 and
  qa5 the best report was the last one, where the learning rate reaches zero.
- qa3, qa4 and qa5 each went on from the best report of the run before. The sequence was not
  planned as a schedule, and it did not end because it had converged: qa5 still gained 111
  pixels, and then the time on the runtime was needed for the carrier.
- Two counts of the same integers can differ by a pixel: 13,610 at the end of qa4, 13,609 when
  qa5 loaded them. Why was not looked into.
- The result differs from #157's weights in 4,508 of the 22,083 integers, 4,467 of them by one
  step and 41 by two. In `qat.py`'s count that is 508 fewer wrong pixels, worth 0.00043 of
  score, for 50 B, which cost 0.00003.

## the carrier

The renderer makes the second frame of a pair from its token map. The first frame is the second
frame warped by `dz_motion.slave`, steered by nine numbers per pair ("knobs"): forward motion,
roll, a shift of the far layer (x, y), a shift of the road layer (x, y), a shear of the road
layer (x, y) and a zoom of the far layer. PoseNet looks at both frames, SegNet only at the
second, which the carrier does not touch.

#157's carrier, which #158 copies, is 4,248 B. On a T4 it gives a PoseNet distortion of 7.8e-08
with #157's renderer weights. With the fine-tuned weights, which it was not made for, it gives
8.6e-02 (in the closing pass of `rt4.py`; that would be a PoseNet term of 0.93). The carrier
here was tuned for the fine-tuned weights: 3,901 B and 4.0e-08. Three things changed against
#157's carrier:

- **A step size per knob.** #157 quantises forward motion with one step and the other eight
  knobs with a second one. A flag in the header adds one multiplier per knob, in sixteenths of
  that step. Here they are 21, 7, 23, 38, 16, 17, 32, 32, 32 in the order above: roll, for
  example, is stored 16/7 times finer than before, the shears and the zoom twice as coarse.
- **Values chosen for distortion and bits together.** For each pair, in coding order,
  `tune/rt4.py` looks for the lattice point with the smallest `lam * PoseNet distortion + bits`.
  It starts from #157's values for the pair. Those were fitted to other second frames, so they
  are first moved to where PoseNet's outputs for the pair match the ground truth again
  (`pre=1`): forward motion is fitted with its own knob, a few secant steps at a time, and
  Newton steps on the other knobs work on the other five outputs, for up to eight rounds or
  until the mean squared residual of those five is below 1e-9. Then a quadratic model of
  PoseNet's response around that point ranks the points of a small lattice box, with forward
  motion set for each point where the model puts its output at zero, and the best of them are
  rendered and evaluated for real. The distortion is the evaluator's PoseNet on the two frames
  the pair renders to, against the evaluator's ground truth; the bits are what the carrier's
  adaptive model charges in the state the earlier pairs left it in. `lam = 2.24e8` is the
  exchange rate between the two score terms at a mean distortion of 2.0e-08. This step alone
  gives 3,869 B and 7.4e-07. Nearly all of that is one pair. The stop test of `pre` does not
  look at the forward-motion output, and for pair 435 the loop ended after its first round
  with that output still far off: a mean squared residual of 0.3 over the six outputs, after
  0.6 for #157's values. The lattice search took the pair to 4.2e-04, which is 96 % of the sum
  over the 600 pairs.
- **Single pairs fitted again, one of them with a patch.** After that step the three largest
  pairs were 435 (4.2e-04), 423 (6.2e-07) and 433 (4.2e-07): together 4.258e-04 of a sum of
  4.42e-04 over the 600 pairs. `tune/rx.py` fits such a pair again on its own: a
  Levenberg-Marquardt fit of the nine knobs, continuous and with the jacobian from autograd,
  and then the lattice search of the second step around the rounded result. It can also give
  the pair a patch, which a second header flag allows: a 3x4 grid of flow vectors (in steps of
  1/16 pixel of the 512x384 working frame) that is added to the warp, and a 6x8 grid of
  brightness offsets (in steps of two grey levels, the same for R, G and B) that is added to
  the warped frame outside the hood. Both grids are upsampled bilinearly, and a patch can have
  either one or both. The fit then includes the grids. They are rounded to their steps one
  after the other, brightness first, each time with a short fit of what is still free. The
  candidate with the smallest `lam * distortion + knob bits + patch bits` wins. For pairs 423
  and 433 that was a fit of the knobs alone: 6.2e-07 -> 1.3e-07 and 4.2e-07 -> 2.3e-08. (With a
  patch, pair 423 came to 4.6e-09, but at `lam` that gain is worth 27 bits and the patch costs
  130.) Pair 435 came to 1.2e-04 with the knobs alone and to 8.0e-06 with a patch of both
  grids, which won. Of the patch's 24 flow values 20 are not zero (up to 2.9 pixels), and of
  its 48 brightness values 16 (up to 6 grey levels); it costs 286 bits. The pair is still the
  largest by far, a third of the final sum of 2.40e-05. A pair without a patch renders as it
  does without the flag.

Both flags sit in the upper bits of the header's pair count, so #157's carrier still decodes
(`dz_motion.decode_blob`).

## how the renderer and the carrier were tuned

The tuning is encoder-side work; inflate has no part in it. It was done on a Colab T4, with the
evaluator's networks and ground truth, so that the values are fitted to the frames a T4 renders.
The scripts are in `tune/`:

| | |
|---|---|
| `kit.py` | the evaluator's networks and ground truth, and this directory's render path, in the batch layout of inflate (8) and of `evaluate.py` (16) |
| `qat.py` | the renderer fine-tune |
| `rtune.py`, `retune.py` | the search for one pair, the bit costs, reading and writing a carrier |
| `rt4.py` | the second step of "the carrier", over all pairs |
| `rx.py` | the third step of "the carrier": single pairs fitted again, with or without a patch |

They expect a data directory with `renderer.bin` and `carrier.bin` (the two sections of #158's
archive, as `rf_format.unpack` returns them) and `tok.u8` (the 600 decoded token maps,
117,964,800 B). `rt4.py` computes the ground truth on its first run and caches it there;
`qat.py` reads SegNet's part of that cache (`G.npy`). The calls, from the repository root and in
the evaluator's environment (`uv run --group cu128 ...`), with `REPO=<repo root>` and
`D=<data dir>` exported. First the renderer, with `Q` standing for
`python submissions/tcm_nn_refine/tune/qat.py --bs 4`:

    Q --out <data dir>/qa1 --epochs 30 --evals 0.5 --lr 0.012 --temp 0.05 --temp-end 0.005
    Q --out <data dir>/qa2 --init <data dir>/qa1.last.npz --epochs 6 --lr 0.004 --temp 0.005 --temp-end 0.002
    Q --out <data dir>/qa3 --init <data dir>/qa2.npz --epochs 14 --lr 0.004 --temp 0.005 --temp-end 0.002
    Q --out <data dir>/qa4 --init <data dir>/qa3.npz --epochs 8 --lr 0.004 --temp 0.005 --temp-end 0.002
    Q --out <data dir>/qa5 --init <data dir>/qa4.npz --epochs 14 --lr 0.004 --temp 0.005 --temp-end 0.002

Then the carrier, in a second data directory that has `qa5.renderer.bin` as its `renderer.bin`
and is otherwise the same (#157's `carrier.bin`, `tok.u8`, the ground truth), and the archive:

    python submissions/tcm_nn_refine/tune/rt4.py <data dir 2>/v5 fresh=1 pre=1 lam=2.24e8 mult=21,7,23,38,16,17,32,32,32
    python submissions/tcm_nn_refine/tune/rx.py <data dir 2>/k7 base=<data dir 2>/v5.npz pairs=423,433,435 var=K,EL adj=a,z iters=300
    python submissions/tcm_nn_refine/rf_format.py replace <archive.zip> renderer <data dir>/qa5.renderer.bin <step.zip>
    python submissions/tcm_nn_refine/rf_format.py replace <step.zip> carrier <data dir 2>/k7.carrier.bin <out.zip>

In `var`, `E` stands for the flow grid and `L` for the brightness grid; a name with neither
letter (`K`) is a fit of the knobs alone. `adj=a` leaves the two shears and the zoom free in the
fit, `adj=z` sets them to zero and holds them there. Every combination of the two is tried, and
for each one the rounded fit and two lattice boxes around it.

The five `qat.py` runs took 6,490 s together (wall-clock; other jobs of this work shared the GPU
during some of them), `rt4.py` 59 minutes (5.9 s per pair) and `rx.py` about 7 minutes.

How the two sections in archive.zip relate to these calls:

- They are the output of exactly these runs, but not every script ran from `tune/`. `qat.py`
  ran as a copy outside the clone; the file in `tune/` has the same sha256. `rt4.py` also ran
  as a copy outside the clone, and imported `kit.py`, `rtune.py`, `retune.py` and
  `dz_motion.py` from a fresh clone at commit `f77b309` (they have not changed since);
  `tune/rt4.py` differs from that copy only in the text at its top. `rx.py` ran from that
  clone.
- The five `qat.py` runs and the `rt4.py` run behind the archive each ran once. Other runs of
  these scripts left nothing in the archive: trials of `qat.py` on the Mac while it was being
  written, trials of the `pre` option on a few pairs (on the Mac, and three times on the first
  16 pairs on Colab), and a first start of the full `rt4.py` command on the weights of qa4,
  which was stopped after 53 pairs when qa5 had finished. Searches over single integers and
  over the 28 steps, with two scripts that are not in this directory, also ran on the Mac and
  on Colab; nothing of their output is in the archive.
- `rx.py` ran three times on the result of `rt4.py`, on pairs 423, 433 and 435 each time and
  with other settings each time:
  - `var=K`, 60 iterations: the three pairs at 3.5e-07, 2.3e-08 and 1.2e-04; carrier 3,868 B,
    PoseNet 2.3e-07 over all pairs.
  - `var=K,L,EL`, 100 iterations: 1.9e-07, 2.3e-08 and 9.2e-06 (a patch of 273 bits); 3,900 B,
    4.2e-08. A brightness grid alone took pair 435 to 6.8e-05 in this run.
  - `var=K,EL`, 300 iterations: 1.3e-07, 2.3e-08 and 8.0e-06 (a patch of 286 bits); 3,901 B,
    4.0e-08. This is the carrier in the archive.

  The three pairs were named by hand, as the three largest after `rt4.py`; the next one, pair
  542, has 1.0e-07. (`pairs=auto` takes every pair above `thr`, 1e-6 by default, which would
  have been pair 435 only.)
- `rx.py` is not repeatable: when it was run twice for the second version of this directory
  (below), with the same command on the same runtime, the first fit of the first pair already
  ended somewhere else, and the two carriers differed (same size, patches for the same pairs,
  2.5391e-08 and 2.5581e-08). The fit takes its jacobian by autograd on the GPU, through
  `grid_sample` and bilinear upsampling among other things, and PyTorch lists the backward
  passes of both as not deterministic on CUDA; that this is the cause was not isolated. The
  three runs above differ in their settings, so they say nothing more about it. `qat.py` also
  backpropagates on the GPU, and it runs with cuDNN's benchmark mode on; whether a second run
  gives the same integers was not tried.
- `rt4.py` does not use autograd. For the second version its first 8 pairs were run a second
  time and came out the same, knob values, distortions and bit costs; the full run was not
  repeated then, and `rt4.py` was not repeated for this one.
- The step multipliers and `lam` are the second version's. The multipliers were picked there by
  comparing three settings on the first 24 pairs, with #157's renderer weights; `lam` was fixed
  beforehand and not varied.

The second version of this directory (commit `916b697`, archive.zip 111,440 B, 0.0866 on the
Colab T4) had #157's renderer weights in the second coding and a carrier tuned as above without
`pre`: 3,909 B, patches for pairs 75, 139 and 423, PoseNet 2.5e-08. The README of that commit
describes it.

## inflate

    bash inflate.sh <archive_dir|archive.zip|payload> <out_dir> [video_names]

Same requirements as #158: `cc`, Python 3 with numpy + torch, and a CUDA GPU for the official run
(runner `linux-nvidia-t4`). Produces `<out_dir>/0.raw` (1200 x 874 x 1164 x 3, headerless uint8
RGB).

Without CUDA, inflate falls back to a sequential CPU port of the same decode loop
(`cpu_codec.py`) and the serial render loop. It decodes the same token maps but needs about 42 s
per map on an Apple M4 Pro, i.e. about 7 hours for the 600 maps, so it is a way to check an
archive without a GPU, not a way to run the 30-minute official evaluation. The frames it renders
are also not the frames a T4 renders (see "local evaluation"), so the CPU path checks the token
coder, not the score. `FZ_DEVICE=cuda|cpu` overrides the choice.

## compress (optional)

    bash compress.sh <source_archive.zip> [out_archive.zip]

Decodes the 600 token maps from the source archive, codes them again with TCM + online CNN +
refine stage, and repacks them with the renderer and carrier sections of the source. A renderer
section that is still in #157's coding is re-coded on the way (`recode_renderer.py`). The source
can be PR #158's archive.zip, an archive made by this directory, or the F1 fusion archive that
#158's own compress.sh starts from. Uses CUDA when available, otherwise the CPU port, which takes
hours per pass. `FRAMES=<n>` codes only the first n maps for a quick, unscorable end-to-end test.
The zip member is written with a fixed timestamp, so equal payloads give equal files.

The script is lossless with respect to its source. It keeps the source's renderer weights and
carrier, so it produces neither the fine-tuned weights nor the carrier described above; those
are put in afterwards. archive.zip in this directory was made from the second version's archive
(111,440 B, commit `916b697`) with the two `rf_format.py replace` commands of the previous
section: the renderer section first (111,490 B), then the carrier (111,482 B).

The second version's archive had been made the same way from the first version's (111,949 B,
commit `fdbf12c`: #158's renderer and carrier sections with this directory's token stream), by
`recode_renderer.py` (111,779 B) and a replacement of the carrier. compress.sh itself, run in
full on the Colab T4 with the first version's archive.zip as the source (fresh clone at commit
`f77b309`, CUDA path, 37 minutes: 899 s to decode the 600 maps and 1,233 s to encode them
again), wrote that 111,779 B file byte for byte (sha256 `a91c4be3...deb8`). It was not run again
in full for the current archive: the token stream is the same, and only a comment of the script
has changed since. With `FRAMES=3` on the CPU path it was; see "what was checked".

## score

0.0863, against 0.0883 for #158. Measured on a Colab T4 with a replica of the official `eval`
workflow, i.e. the steps of `.github/workflows/eval.yml` in the same order: checkout, `curl -L`
of archive.zip into this directory, git-lfs, `uv sync --group cu128`, ffmpeg, and then
`uv run --group cu128 bash evaluate.sh --device cuda --submission-dir ./submissions/tcm_nn_refine`.
The replica was run twice, each time from a fresh clone at commit `cf6981c`. The commits after
it change texts only (this README, NOTICE.txt, a comment in compress.sh). One step was not the
workflow's: archive.zip had not been published yet, so `curl -L` read it from a local file
(111,482 B, sha256 `d08889d9...1de8`) and not from a release link. The file published since
is that file ("what was checked"). The two runs gave the same 0.raw and the same report.txt,
apart from the name of the clone's directory in two lines of the report's header. The result
lines of the report:

    === Evaluation results over 600 samples ===
      Average PoseNet Distortion: 0.00000004
      Average SegNet Distortion: 0.00011442
      Submission file size: 111,482 bytes
      Original uncompressed size: 37,545,489 bytes
      Compression Rate: 0.00296925
      Final score: 100*segnet_dist + √(10*posenet_dist) + 25*rate = 0.09

The printed digits are too few to compute the score from. `evaluate.py` with nothing changed but
its print formats, run on the first run's 0.raw, prints PoseNet 3.998790e-08 and SegNet
1.144240e-04, which gives 0.011442 + 0.000632 + 0.074231 = 0.08631.

Against #158's official result (SegNet 0.00011876, PoseNet 0.00000008, 113,426 B, 0.0883):

- SegNet goes from 0.00011876 to 0.00011442, i.e. from 14,010 wrong pixels of 117,964,800 to
  13,498: 100 times the difference is 0.00043.
- The archive is 1,944 B smaller: 25 * 1,944 / 37,545,489 = 0.00129.
- The PoseNet term goes from sqrt(10 * 7.8e-08) = 0.00088 to sqrt(10 * 4.0e-08) = 0.00063.

A Colab T4 is not the official `linux-nvidia-t4` runner. #158 was measured on Colab before it
was submitted, and its official evaluation then printed the same two distortion values. The
first version of this directory (commit `fdbf12c`, 0.0873 on the Colab T4) could lean on that,
because its 0.raw there had the sha256 #158's README gives for #158's own Colab runs. This
version cannot: with other renderer weights both frames of every pair are new, and both
distortion values hold on the official runner only as far as that runner's GPU computes the
frames the way the Colab T4 does. The size of that risk in numbers: the archive's bytes are
fixed and cost 0.074231. To fall behind #158, the two distortion terms together would have to
come out above 0.014054; here they are 0.012075. That is 2,334 more wrong SegNet pixels (17 %
more), or a PoseNet distortion of 6.8e-07, 17 times the value measured here.

## what was checked, and what was not

### the token coder

`tcm_row/tcm_row.c`, `cpu_codec.py`, `e21_codec.py` and the token stream have not changed since
the first version of this directory (commit `fdbf12c`, archive.zip 111,949 B). These checks were
made then. On an Apple M4 Pro (macOS, arm64, no CUDA):

- The token stream in archive.zip is the output of three independent encodes of all 600 maps that
  agree byte for byte: the arm64 build, an x86-64-v3 (AVX2) build run under Rosetta, and the
  prototype the stage was developed in.
- A full decode of that stream with the command-line coder returns the 600 token maps exactly.
- With the stage off (`TCM_RF=0`), the same coder reproduces #158's 96,928 B token stream byte for
  byte from the 600 maps, and decodes #158's stream back to them.
- Builds of the coder instrumented with clang's sanitizers give the same bytes and no report over
  all 600 maps: an arm64 encode with AddressSanitizer + UndefinedBehaviorSanitizer, and an
  x86-64-v3 decode with UndefinedBehaviorSanitizer. The same two runs with every malloc'd byte
  and every automatic variable starting as 0xAA (`-ftrivial-auto-var-init=pattern` plus a malloc
  wrapper) also give the same bytes, so nothing depends on what fresh memory happens to contain.
- `evaluate.sh --device cpu` on the first version, end to end, with one substitution: the CNN's
  forward and training steps were computed by C kernels from a local test harness (macOS only,
  not part of this directory; same integers, about 8x faster than the plain-torch port).
  Everything else ran as shipped, and the decoded token maps had the expected sha256. See "local
  evaluation" below.
- The CPU port as shipped (`cpu_codec.py`, plain torch): the first 3 maps of the archive, and
  the first 3 maps of PR #158's archive.zip (stage off), decode to the reference maps.
- The compress.sh of that version, end to end from PR #158's archive.zip with `FRAMES=3` on the
  CPU path: its token stream equals the command-line encode of the same 3 maps and decodes back
  to them.

On a Colab T4 (Tesla T4, 2 vCPU Xeon at 2.0 GHz with AVX2, Ubuntu 24.04, gcc 13.3,
Python 3.11.18, torch 2.9.0+cu128, DALI 1.52.0), at commit `fdbf12c`:

- The replica of the official `eval` workflow from a fresh checkout, with archive.zip fetched by
  `curl -L` from a release link. inflate.sh built `tcm_row.c` with gcc (`-O3 -march=x86-64-v3`),
  decoded the 600 token maps on the CUDA path (sha256 as expected) and rendered 0.raw with sha256
  `e9da9807...b5ff`, the hash #158's README gives for #158's Colab runs. Score 0.0873 (PoseNet
  7.79576e-08, SegNet 0.00011876, 111,949 B).
- The compress.sh of that version on the CUDA path, with that archive.zip as the source: the
  stored member of its output was byte-identical to the one in the source. So the token stream,
  which was encoded on the Mac, is also what a T4 encodes.

### the renderer coding and the carrier format

These checks were made for the second version of this directory (commit `916b697`, archive.zip
111,440 B, sha256 `40a9bd9a...58fa`). One thing that inflate runs has changed since:
`inflate_rf.py` had a list of the section sizes it accepted, and commit `cf6981c` replaced it by
a check of the decoded carrier's shape (600 rows of 9 or 81 values). A first replica attempt
for the fine-tuned weights, from a clone at `916b697` and with the carrier of the second
`rx.py` run listed above (an archive of 111,481 B), stopped at that list
(`AssertionError: unexpected section size`) before it decoded anything.

On the Mac:

- That archive.zip was built twice from the first version's archive.zip, with
  `recode_renderer.py` and a replacement of the carrier, once on the Mac and once on Colab. Same
  file both times.
- `recode_renderer.py` compares all 28 tensors (22,083 integers) and the 28 steps of its decoded
  output with the source section before it writes. The old and the new section also give the
  same weights through `dz_render.decode`.
- #157's carrier decodes to the same 600 x 9 float32 values with the first version's
  `dz_motion.py` and with the current one. The second version's carrier decodes to 600 x 81
  values, with patches at pairs 75, 139 and 423 and nowhere else.
- The serial CPU render of the first version's archive.zip and of the second version's: all 600
  second frames are byte-identical, all 600 first frames differ. (0.raw has sha256
  `2d7dceea...e75b` for the first version, as in "local evaluation", and `3c6fc7db...a291` for
  the second.)
- compress.sh with `FRAMES=3` on the CPU path, from the first version's archive.zip (renderer
  re-coded, 12,141 B -> 11,971 B) and again from its own output (renderer copied): the second
  output is byte-identical to the first.

On the Colab T4 described above:

- `rt4.py` and `rx.py` decode the carrier they wrote and compare it with the values they chose.
  Then they evaluate it once more through `kit.py`: PoseNet 2.5391e-08 and 14,010 SegNet errors
  in 117,964,800 pixels (0.00011876), the values `evaluate.py` measured afterwards. The same
  pass gives 7.7958e-08 for #157's carrier through the current `dz_motion.py`, which is what the
  first version's evaluation printed.
- `evaluate.sh --device cuda` in full, twice: on a prepared tree with the code of commit
  `839ff35`, and in a fresh-clone replica of the `eval` workflow at `f77b309`. The token maps
  had the expected sha256 both times, the two reports are identical (PoseNet 2.539083e-08 and
  SegNet 1.187642e-04 with the print formats widened, 0.0866), and so are the two 0.raw files
  (sha256 `0973938c...ea77`).
- From the fresh clone at `f77b309`: the scripts in `tune/` compared with the ones that had run,
  `rt4.py` again on the first 8 pairs, and `rx.py` again in full. The first two agree; the
  `rx.py` run does not reproduce the carrier. See "how the renderer and the carrier were tuned".
- compress.sh in full on the CUDA path, in that clone, with the first version's archive.zip as
  the source: the decoded token maps had the expected sha256, the new token stream was 95,451 B
  again, and the output was byte-identical to the 111,779 B file `recode_renderer.py` had
  given. `rf_format.py replace` with the carrier then gave the second version's archive.zip
  itself.

### the fine-tuned weights and the current carrier

On the Colab T4:

- `qat.py` decodes every section it writes and compares the 28 steps and all integers with the
  ones it trained before the file is written.
- `rt4.py` and `rx.py`, as for the second version: the carrier each wrote decodes to the values
  it chose. The closing pass of `rx.py` through `kit.py` gives PoseNet 3.9988e-08 and 13,498
  SegNet errors in 117,964,800 pixels; `evaluate.py` afterwards measured 3.998790e-08 and the
  same 13,498 pixels.
- The replica of the `eval` workflow from a fresh clone at `cf6981c`, described in "score". The
  token maps had the expected sha256. 0.raw has sha256 `653128d5...c5b8`.
- The replica a second time, from another fresh clone at `cf6981c`: the same token maps, the
  same results in report.txt and the same 0.raw.
- `evaluate.py` with only its print formats widened, on the first run's 0.raw, for the digits
  quoted in "score".

On the Mac:

- archive.zip was put together twice with the two `rf_format.py replace` commands, on Colab and
  on the Mac: same file (sha256 `d08889d9...1de8`). The two sections did not travel as files. They
  were printed on Colab as text, the renderer as a list of the changed integers and the carrier
  as base64, and rebuilt on the Mac; the equal sha256 of the two archives covers both.
- archive.zip was published as a release asset after the two replica runs. `curl -L` of its
  link returns 111,482 B with that sha256. No replica has been run from the link.
- The renderer section in archive.zip against #157's, both through the decoder: same network
  dimensions, same 28 steps, 4,508 of the 22,083 integers different (4,467 by one, 41 by two).
- The carrier in archive.zip decodes to 600 x 81 values, with a patch at pair 435 and nowhere
  else.
- The check of the carrier that replaced the size list in `inflate_rf.py`: it accepts the
  carrier sections of PR #158's archive.zip and of the three versions of this directory, and
  rejects one whose pair count was changed to 599.
- compress.sh with `FRAMES=3` on the CPU path, with archive.zip as the source: the renderer and
  carrier sections of the output are byte-identical to the source's (a renderer section that
  is already in the second coding is copied), and the token stream of the 3 maps, 815 B, is
  byte-identical to the one in the first version's 3-map check.

### not checked

- The official `linux-nvidia-t4` runner itself. The Colab runtime has the same GPU model and,
  through `uv sync --group cu128`, the same torch and DALI versions, but it is another machine.
  See the last paragraph of "score" for what that means for the two distortion terms.
- The current archive on the CPU, neither rendered nor evaluated. "local evaluation" is the
  first version's.
- A full run of the plain-torch CPU port (about 7 hours). It was compared on 3 maps only.
- compress.sh on the CUDA path from any source but the first version's archive.zip (PR #158's
  archive.zip was only used on the CPU path, with `FRAMES=3`, and by the first version's
  script), and compress.sh starting from the F1 fusion archive on either path.
- A repeat of any tuning run behind the current archive with the same settings: the five
  `qat.py` runs and the `rt4.py` run each ran once, and the three runs of `rx.py` had three
  different settings. For the second version, the first 8 pairs of `rt4.py` and all of `rx.py`
  were run again.
- Why two runs of `rx.py` differ; see "how the renderer and the carrier were tuned" for what is
  known.

## local evaluation

Measured with the first version of this directory (commit `fdbf12c`, archive.zip 111,949 B,
0.0873 on the Colab T4) and not repeated for the current archive.

`evaluate.sh --device cpu` on the same Apple M4 Pro, with the CNN steps computed by the harness
kernels described above:

| | |
|---|---|
| decoded token maps | sha256 `bb4e302a...ac40`, as expected |
| Average PoseNet Distortion | 0.00014066 |
| Average SegNet Distortion | 0.00027564 |
| archive | 111,949 B |
| Compression Rate | 0.00298169 |
| score | 0.1396 (CPU evaluation, not the official number) |
| time | inflate.sh 62.2 min (token decode 3,528 s, render 201 s), evaluate.sh 71.6 min |

This is far from the 0.0873 measured on a T4, and the reason is not the token coder. Two things
differ from the official evaluation, and this run cannot separate them:

- The frames. The render path inherited from #157 is floating point, and on the CPU it does not
  produce the frames a T4 produces: 0.raw has sha256 `2d7dceea...e75b` here and
  `e9da9807...b5ff` on the Colab T4.
- The evaluator. `evaluate.py --device cpu` decodes the ground truth with PyAV instead of DALI
  and runs SegNet and PoseNet on the CPU.

PR #158's own archive.zip gets the same result under these conditions. Its token stream decodes
to the same 600 maps, and its renderer and carrier sections, rendered here from those maps, give
a 0.raw with the same sha256 (`2d7dceea...e75b`). The evaluator therefore sees the same frames,
the distortion terms are the same, and with 1,477 more bytes its score is 0.1406.

So this run shows that the directory works end to end through `evaluate.sh` on a machine without
a GPU and decodes the right token maps. It says nothing about the score; the T4 run in "score"
does.

For the second version only the render was repeated on the CPU (see above). For the current
archive nothing was: both of its frames are new, and what the CPU makes of them would not say
anything about the T4.

## timing

The two replica runs of the current archive on the Colab T4 (2 vCPU Xeon at 2.0 GHz) took
1,086 s and 1,081 s for `evaluate.sh --device cuda`, of which inflate.sh took 1,024 s and
1,022 s. In the first one the Python step of inflate was 1,017 s: 1,014 s for the token decode,
with the render overlapped (its worker was busy for 242 s) and finishing 0.7 s after the
decode. Inside the decode loop the C coder accounts for 555 s, the row-wise GPU inference for
212 s, and the loop waited 18 s in total for CNN training steps. The second run measured
1,009 s for the decode. (The second version's two runs, with the same token stream, took
1,064 s each.)

The whole jobs were 1,120 s and 1,119 s of the 1,800 s limit, but only 23 s and 26 s of that
were environment setup, because the runtime still had the package cache of earlier runs. On a
fresh runtime the setup took 137 s (first version), which would make about 1,230 s. Colab
sessions also differ among themselves: the first version's run, in another session, measured
1,124 s for the same token decode and 1,336 s for its whole job.

#158's README reports 1,054 s for `evaluate.sh` on the same kind of Colab runtime. The official
runner is faster than Colab: #158's official run took 955 s for the whole job, 745 s of it in
inflate.sh, against 996 s for inflate.sh on Colab. Scaled by that ratio, the 1,024 s of
inflate.sh here become about 770 s, and with the 210 s that the rest of #158's official job
took, the whole job about 16 minutes; without any scaling, the Colab numbers above make about
21 minutes. The limit is 30. The scaled number is an estimate; the Colab numbers are
measurements.
