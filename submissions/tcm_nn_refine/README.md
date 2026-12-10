# tcm_nn_refine

PR #158 (`tcm_online_nn`) plus one more modelling stage in front of the arithmetic coder of the
token stream. Nothing in the frame reconstruction changes: the decoded token maps (sha256
`bb4e302a...ac40`) and the render path are #158's / #157's. Only the token stream is smaller.

| | token stream | archive.zip |
|---|---|---|
| PR #158 | 96,928 B | 113,426 B |
| this directory | 95,451 B | 111,949 B |

archive.zip = 100 B zip container + 9 B header + 12,141 B renderer + 4,248 B carrier + 95,451 B
token stream (one stored member `p`, the layout of #158; the renderer and carrier sections are
byte-identical to #158's). See NOTICE.txt for what comes from which submission.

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
refine stage, and repacks them with the renderer and carrier sections of the source. The source
can be PR #158's archive.zip, an archive made by this directory, or the F1 fusion archive that
#158's own compress.sh starts from. Uses CUDA when available, otherwise the CPU port, which takes
hours per pass. `FRAMES=<n>` codes only the first n maps for a quick, unscorable end-to-end test.
On a Colab T4 the full script takes about 38 minutes (decode 926 s, then the encode). The zip
member it writes carries the current time, so two outputs with the same payload are not
byte-identical zip files.

## score

0.0873, against 0.0883 for #158. Measured on a Colab T4 with a replica of the official `eval`
workflow, i.e. the steps of `.github/workflows/eval.yml` in the same order: checkout, `curl -L`
of archive.zip into this directory, git-lfs, `uv sync --group cu128`, ffmpeg, and then
`uv run --group cu128 bash evaluate.sh --device cuda --submission-dir ./submissions/tcm_nn_refine`.
The run used commit `fdbf12c`; the commits after it only edit this README. Its report.txt:

    === Evaluation results over 600 samples ===
      Average PoseNet Distortion: 0.00000008
      Average SegNet Distortion: 0.00011876
      Submission file size: 111,949 bytes
      Original uncompressed size: 37,545,489 bytes
      Compression Rate: 0.00298169
      Final score: 100*segnet_dist + √(10*posenet_dist) + 25*rate = 0.09

`evaluate.py` prints two decimals. The three terms are 0.011876 + 0.000894 + 0.074542 = 0.0873.

The distortion terms are the ones the official evaluation printed for #158 (SegNet 0.00011876,
PoseNet 0.00000008), as they have to be: the token maps are the same, and the rendered 0.raw has
sha256 `e9da9807...b5ff`, which is the hash #158's README gives (as `e9da9807...`) for its own
Colab T4 runs. The whole difference to #158 is the rate term, 1,477 B:

    25 * 1,477 / 37,545,489 = 0.00098

A Colab T4 is not the official `linux-nvidia-t4` runner. #158 was measured the same way before
it was submitted, and its official evaluation then printed the same two distortion values. A CPU
evaluation does not give this score, for this archive or for #158's (see "local evaluation").

## what was checked, and what was not

Checked on an Apple M4 Pro (macOS, arm64, no CUDA):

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
- `evaluate.sh --device cpu` on this directory, end to end, with one substitution: the CNN's
  forward and training steps were computed by C kernels from a local test harness (macOS only,
  not part of this directory; same integers, about 8x faster than the plain-torch port).
  Everything else ran as shipped, and the decoded token maps had the expected sha256. See "local
  evaluation" below.
- The CPU port as shipped (`cpu_codec.py`, plain torch): the first 3 maps of this archive, and
  the first 3 maps of PR #158's archive.zip (stage off), decode to the reference maps.
- `compress.sh` end to end from PR #158's archive.zip with `FRAMES=3` on the CPU path: its token
  stream equals the command-line encode of the same 3 maps and decodes back to them.

Checked on a Colab T4 (Tesla T4, 2 vCPU Xeon at 2.0 GHz with AVX2, Ubuntu 24.04, gcc 13.3,
Python 3.11.18, torch 2.9.0+cu128, DALI 1.52.0), at commit `fdbf12c`:

- The replica of the official `eval` workflow described in "score", from a fresh checkout.
  inflate.sh built `tcm_row.c` with gcc (`-O3 -march=x86-64-v3`), decoded the 600 token maps on
  the CUDA path (sha256 as expected) and rendered 0.raw (sha256 `e9da9807...b5ff`); evaluate.py
  then wrote the report quoted there. The archive was the one `curl -L` fetched from the release
  link given in the pull request, 111,949 B with sha256 `87ce5d40...926d`.
- `compress.sh` on the CUDA path, with that archive.zip as the source. It decoded the 600 token
  maps (sha256 as expected), coded them again and repacked them. The new archive has the same
  111,949 B, and its stored member is byte-identical to the one in archive.zip (sha256
  `4c60fa30...140c`); the two zip files differ only in the six bytes that hold the member's
  modification time. So the token stream in archive.zip, which was encoded on the Mac, is also
  what a T4 encodes.

Not checked:

- The official `linux-nvidia-t4` runner itself. The Colab runtime has the same GPU model and,
  through `uv sync --group cu128`, the same torch and DALI versions, but it is another machine.
- A full run of the plain-torch CPU port (about 7 hours). It was compared on 3 maps only.
- compress.sh on the CUDA path from any other source (PR #158's archive.zip was only used on the
  CPU path, with `FRAMES=3`), and compress.sh starting from the F1 fusion archive on either
  path.

## local evaluation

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

## timing

The Colab T4 run in "score" (2 vCPU Xeon at 2.0 GHz) took 137 s for the environment setup and
1,199 s for `evaluate.sh`, together 1,336 s of the 1,800 s limit. inflate.sh was 1,137 s of
that: 1,124 s for the token decode, with the render overlapped and finishing 0.7 s after it.
Inside the decode loop the C coder accounts for 572 s, the row-wise GPU inference for 213 s, and
the loop waited 18 s in total for CNN training steps.

#158's README reports 1,054 s for `evaluate.sh` on the same kind of Colab runtime, so the refine
stage costs about 145 s there. The official runner is faster than Colab: #158's official run
took 955 s for the whole job, 745 s of it in inflate.sh, against 996 s for inflate.sh on Colab.
Scaled the same way, this submission should need about 18 minutes there. That last number is
an estimate; the Colab numbers are measurements.
