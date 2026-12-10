# tcm_nn_refine

PR #158 (`tcm_online_nn`) with three changes:

1. one more modelling stage in front of the arithmetic coder of the token stream ("the refine
   stage"): the same 600 token maps in 1,477 fewer bytes;
2. a second coding of the renderer's weights: the same weights in 170 fewer bytes;
3. a re-tuned pose carrier: 339 fewer bytes, and a PoseNet distortion of 2.5e-08 instead of
   7.8e-08 (both measured on a Colab T4).

The decoded token maps (sha256 `bb4e302a...ac40`) and the renderer network are #158's / #157's.
The second frame of every pair, the only frame SegNet sees, does not depend on the carrier and is
rendered as before. The first frame of every pair is new, because the carrier is what makes it.

| | token stream | renderer | carrier | archive.zip |
|---|---|---|---|---|
| PR #158 | 96,928 B | 12,141 B | 4,248 B | 113,426 B |
| this directory | 95,451 B | 11,971 B | 3,909 B | 111,440 B |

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
  prior widths). They were chosen on this renderer's weights, which are the only weights the
  coder has been used on.

One bit of the section's dilation-count byte selects the coder, so #157's renderer section still
decodes. `recode_renderer.py` converts a section and decodes its own output before it writes
anything: 12,141 B -> 11,971 B, with all 22,083 integers and the 28 steps unchanged.

## the carrier

The renderer makes the second frame of a pair from its token map. The first frame is the second
frame warped by `dz_motion.slave`, steered by nine numbers per pair ("knobs"): forward motion,
roll, a shift of the far layer (x, y), a shift of the road layer (x, y), a shear of the road
layer (x, y) and a zoom of the far layer. PoseNet looks at both frames, SegNet only at the
second, which the carrier does not touch.

#157's carrier, which #158 copies, is 4,248 B and gives a PoseNet distortion of 7.8e-08 on a T4.
The carrier here is 3,909 B and gives 2.5e-08. Three things changed:

- **A step size per knob.** #157 quantises forward motion with one step and the other eight
  knobs with a second one. A flag in the header adds one multiplier per knob, in sixteenths of
  that step. Here they are 21, 7, 23, 38, 16, 17, 32, 32, 32 in the order above: roll, for
  example, is stored 16/7 times finer than before, the shears and the zoom twice as coarse.
- **Values chosen for distortion and bits together.** For each pair, in coding order,
  `tune/rt4.py` looks for the lattice point with the smallest `lam * PoseNet distortion + bits`.
  A quadratic model of PoseNet's response around #157's values ranks the points of a small
  lattice box, and the best of them are rendered and evaluated for real. The distortion is the
  evaluator's PoseNet on the two frames the pair renders to, against the evaluator's ground
  truth; the bits are what the carrier's adaptive model charges in the state the earlier pairs
  left it in. `lam = 2.24e8` is the exchange rate between the two score terms at a mean
  distortion of 2.0e-08. This step alone gives 3,863 B and 4.2e-08.
- **Patches for three pairs.** After that step, pairs 75, 139 and 423 held 40% of the remaining
  distortion (1.0e-05 of a sum of 2.5e-05 over the 600 pairs). A second header flag lets a pair
  carry a patch: a 3x4 grid of flow vectors (in steps of 1/16 pixel of the 512x384 working
  frame) that is added to the warp, and a 6x8 grid of brightness offsets (in steps of two grey
  levels, the same for R, G and B) that is added to the warped frame outside the hood. Both
  grids are upsampled bilinearly, and a patch can have either one or both. Pairs 75 and 423 use
  the flow grid, pair 139 the brightness grid (`tune/rx.py`). The three patches cost 370 bits
  and take the three pairs from 1.0e-05 to 2.5e-07. A pair without a patch renders exactly as
  before.

Both flags sit in the upper bits of the header's pair count, so #157's carrier still decodes
(`dz_motion.decode_blob`).

### how it was tuned

The tuning is encoder-side work; inflate has no part in it. It was done on a Colab T4, with the
evaluator's PoseNet and ground truth, so that the values are fitted to the frames a T4 renders.
The scripts are in `tune/`:

| | |
|---|---|
| `kit.py` | the evaluator's networks and ground truth, and this directory's render path, in the batch layout of inflate (8) and of `evaluate.py` (16) |
| `rtune.py`, `retune.py` | the search for one pair, the bit costs, reading and writing a carrier |
| `rt4.py` | the second step above, over all pairs |
| `rx.py` | the patches |

They expect a data directory with `renderer.bin` and `carrier.bin` (the two sections of #158's
archive, as `rf_format.unpack` returns them) and `tok.u8` (the 600 decoded token maps,
117,964,800 B). The ground truth is computed on the first run and cached there. The calls, from
the repository root and in the evaluator's environment (`uv run --group cu128 ...`), with
`REPO=<repo root>` and `D=<data dir>` exported:

    python submissions/tcm_nn_refine/tune/rt4.py <data dir>/v2 fresh=1 lam=2.24e8 mult=21,7,23,38,16,17,32,32,32
    python submissions/tcm_nn_refine/tune/rx.py <data dir>/v3 base=<data dir>/v2.npz var=L,EL,E adj=a,z
    python submissions/tcm_nn_refine/rf_format.py replace <archive.zip> carrier <data dir>/v3.carrier.bin <out.zip>

The first took 54 minutes on the T4 (5.4 s per pair), the second 4 minutes.

How the carrier in archive.zip relates to these calls:

- It is the output of exactly these two runs, but they were made with the scripts in a scratch
  directory, not from `tune/`. The files in `tune/` are the ones that ran, with one exception:
  `rt4.py` ran with an earlier revision of `retune.py` and `dz_motion.py`, from before the
  patches existed. Afterwards the five scratch scripts were compared with the files in `tune/`
  of a fresh clone at commit `f77b309`: byte for byte the same.
- `rt4.py` was then run again from that clone for the first 8 pairs (`n=8`), with the current
  `retune.py` and `dz_motion.py`. It chose the same knob values as the full run had for those
  pairs, with the same distortions and bit costs. The 54-minute run was not repeated in full, so
  whether it comes out the same for all 600 pairs is not known.
- `rx.py` was also run again from that clone, with the same command on the same runtime, and it
  did not reproduce the carrier. The run is not repeatable: the first fit of the first pair
  already ends somewhere else (5.34e-06 instead of 5.27e-06 once its knobs are rounded). The fit
  takes its jacobian by autograd on the GPU, through `grid_sample` and bilinear upsampling among
  other things, and PyTorch lists the backward passes of both as not deterministic on CUDA; that
  this is the cause was not isolated. The second run gave a carrier of the same size (3,909 B)
  with patches for the same three pairs and the same grid for each, but 3.7e-07 instead of
  2.5e-07 for the three pairs together and a mean PoseNet distortion of 2.5581e-08 instead of
  2.5391e-08. archive.zip holds the first run's carrier (sha256 `781d49a9...5895`; the second
  run's has `21a0c1d3...710b`).
- The step multipliers were picked by comparing three settings on the first 24 pairs. `lam` was
  fixed beforehand and not varied; the mean distortion it assumes (2.0e-08) is lower than what
  the two steps reached (4.2e-08, then 2.5e-08).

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

The script is lossless with respect to its source. It keeps the source's carrier, so it does not
produce the carrier described above; that one is put in afterwards. archive.zip in this
directory was made from the archive of the first version of this directory (111,949 B, commit
`fdbf12c`: #158's renderer and carrier sections with this directory's token stream) in two steps:

    python recode_renderer.py <first archive.zip> <step1.zip>                                 # 111,779 B
    python rf_format.py replace <step1.zip> carrier <data dir>/v3.carrier.bin <archive.zip>   # 111,440 B

compress.sh itself, run in full on the Colab T4 with the first version's archive.zip as the
source (fresh clone at commit `f77b309`, CUDA path, 37 minutes: 899 s to decode the 600 maps and
1,233 s to encode them again), wrote the same 111,779 B file as the first command, byte for byte
(sha256 `a91c4be3...deb8`). The second command, applied to that output, gave archive.zip (sha256
`40a9bd9a...58fa`).

## score

0.0866, against 0.0883 for #158. Measured on a Colab T4 with a replica of the official `eval`
workflow, i.e. the steps of `.github/workflows/eval.yml` in the same order: checkout, `curl -L`
of archive.zip into this directory, git-lfs, `uv sync --group cu128`, ffmpeg, and then
`uv run --group cu128 bash evaluate.sh --device cuda --submission-dir ./submissions/tcm_nn_refine`.
The run used a fresh clone at commit `f77b309`; the commits after it only edit this README. One
step was not the workflow's: archive.zip had not been published yet, so `curl -L` read it from a
local file (111,440 B, sha256 `40a9bd9a...58fa`) and not from a release link. Its report.txt:

    === Evaluation results over 600 samples ===
      Average PoseNet Distortion: 0.00000003
      Average SegNet Distortion: 0.00011876
      Submission file size: 111,440 bytes
      Original uncompressed size: 37,545,489 bytes
      Compression Rate: 0.00296813
      Final score: 100*segnet_dist + √(10*posenet_dist) + 25*rate = 0.09

The printed digits are too few to compute the score from. With the PoseNet value as printed
(3e-08) the three terms are 0.011876 + 0.000548 + 0.074203 = 0.0866. `evaluate.py` with nothing
changed but its print formats, run on the same 0.raw, prints PoseNet 2.539083e-08 and SegNet
1.187642e-04, which gives 0.011876 + 0.000504 + 0.074203 = 0.08658.

Against #158's official result (SegNet 0.00011876, PoseNet 0.00000008, 113,426 B, 0.0883):

- SegNet is unchanged at 0.00011876: same token maps, same second frames.
- The archive is 1,986 B smaller: 25 * 1,986 / 37,545,489 = 0.00132.
- The PoseNet term goes from sqrt(10 * 7.8e-08) = 0.00088 to sqrt(10 * 2.5e-08) = 0.00050.

A Colab T4 is not the official `linux-nvidia-t4` runner. #158 was measured on Colab before it
was submitted, and its official evaluation then printed the same two distortion values. The
first version of this directory (commit `fdbf12c`, 0.0873 on the Colab T4) could lean on that,
because its 0.raw there had the sha256 #158's README gives for #158's own Colab runs. This
version cannot do so for the PoseNet term: its first frames are new, and its PoseNet value holds
on the official runner only as far as that runner's GPU renders them the way the Colab T4 does.
The size of that risk in numbers: to fall behind #158, the PoseNet distortion would have to come
out above 4.9e-07, 19 times the value measured here.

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

### the renderer coding and the carrier

On the Mac:

- archive.zip was built twice from the first version's archive.zip with the two commands in
  "compress", once on the Mac and once on Colab. Same file both times (sha256 `40a9bd9a...58fa`).
- `recode_renderer.py` compares all 28 tensors (22,083 integers) and the 28 steps of its decoded
  output with the source section before it writes. The old and the new section also give the
  same weights through `dz_render.decode`.
- #157's carrier decodes to the same 600 x 9 float32 values with the first version's
  `dz_motion.py` and with the current one. The new carrier decodes to 600 x 81 values, with
  patches at pairs 75, 139 and 423 and nowhere else.
- The serial CPU render of the first version's archive.zip and of the current one: all 600
  second frames are byte-identical, all 600 first frames differ. (0.raw has sha256
  `2d7dceea...e75b` for the first version, as in "local evaluation", and `3c6fc7db...a291` for
  the current archive.)
- The current compress.sh with `FRAMES=3` on the CPU path, from the first version's archive.zip
  (renderer re-coded, 12,141 B -> 11,971 B) and again from its own output (renderer copied): the
  second output is byte-identical to the first.

On the Colab T4 described above:

- `rt4.py` and `rx.py` decode the carrier they wrote and compare it with the values they chose.
  Then they evaluate it once more through `kit.py`: PoseNet 2.5391e-08 and 14,010 SegNet errors
  in 117,964,800 pixels (0.00011876), the values `evaluate.py` measured afterwards. The same
  pass gives 7.7958e-08 for #157's carrier through the current `dz_motion.py`, which is what the
  first version's evaluation printed.
- `evaluate.sh --device cuda` in full, twice: on a prepared tree with the code of commit
  `839ff35`, and in the fresh-clone replica at `f77b309` described in "score". The token maps
  had the expected sha256 both times, the two reports are identical, and so are the two 0.raw
  files (sha256 `0973938c...ea77`).
- `evaluate.py` with only its print formats widened, on the first run's 0.raw, for the digits
  quoted in "score".
- From the fresh clone at `f77b309`: the scripts in `tune/` compared with the ones that had run,
  `rt4.py` again on the first 8 pairs, and `rx.py` again in full. The first two agree; the
  `rx.py` run does not reproduce the carrier. See "how it was tuned".
- The current compress.sh in full on the CUDA path, in that clone, with the first version's
  archive.zip as the source: the decoded token maps had the expected sha256, the new token
  stream was 95,451 B again, and the output was byte-identical to the 111,779 B file of the
  first command in "compress". `rf_format.py replace` with the carrier then gave archive.zip
  itself (sha256 `40a9bd9a...58fa`).

### not checked

- The official `linux-nvidia-t4` runner itself. The Colab runtime has the same GPU model and,
  through `uv sync --group cu128`, the same torch and DALI versions, but it is another machine.
  See the last paragraph of "score" for what that means for the PoseNet term.
- A byte comparison of the second frames with #158's on a T4. On the T4 only the SegNet result
  was compared (the same 14,010 errors); the byte comparison was made on the CPU.
- An evaluation of the current archive on the CPU. "local evaluation" is the first version's.
- A full run of the plain-torch CPU port (about 7 hours). It was compared on 3 maps only.
- compress.sh on the CUDA path from any source but the first version's archive.zip (PR #158's
  archive.zip was only used on the CPU path, with `FRAMES=3`, and by the first version's
  script), and compress.sh starting from the F1 fusion archive on either path.
- A repeat of the full `rt4.py` run. Only its first 8 pairs were run again.
- Why two runs of `rx.py` differ; see "how it was tuned" for what is known.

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

For the current archive only the render was repeated on the CPU (see above). Its second frames
are the first version's, so SegNet would see the same frames; what PoseNet makes of the new
first frames on the CPU was not measured, and it would not say anything about the T4 either.

## timing

The two full `evaluate.sh --device cuda` runs of the current archive on the Colab T4 (2 vCPU
Xeon at 2.0 GHz) took 1,064 s each. In the replica the Python step of inflate was 991 s: 989 s
for the token decode, with the render overlapped (its worker was busy for 247 s) and finishing
0.5 s after the decode. Inside the decode loop the C coder accounts for 532 s, the row-wise GPU
inference for 215 s, and the loop waited 18 s in total for CNN training steps. The other run
measured 997 s for the decode.

The replica's whole job was 1,101 s of the 1,800 s limit, but only 26 s of that were environment
setup, because the runtime still had the package cache of earlier runs. On a fresh runtime the
setup took 137 s (first version), which would make about 1,210 s. Colab sessions also differ
among themselves: the first version's run, in another session, measured 1,124 s for the same
token decode and 1,336 s for its whole job.

#158's README reports 1,054 s for `evaluate.sh` on the same kind of Colab runtime. The official
runner is faster than Colab: #158's official run took 955 s for the whole job, 745 s of it in
inflate.sh, against 996 s for inflate.sh on Colab. Scaled the same way, this submission should
need 16 to 19 minutes there. That last number is an estimate; the Colab numbers are measurements.
