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

## expected score

0.0873 on the official `linux-nvidia-t4` evaluation, against 0.0883 for #158. The distortion
terms are #158's (SegNet 0.00011876, PoseNet 0.00000008, together 0.012770) because the frames
come from the same token maps through the same code; the rate term drops by 1,477 B:

    0.012770 + 25 * 111,949 / 37,545,489 = 0.08731

This number is derived, not measured: the submission has not been run on a T4. A CPU evaluation
does not give it, for this archive or for #158's (see "local evaluation").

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

Not checked:

- The CUDA path of inflate.sh and compress.sh (no GPU here). It is #158's code; the only
  differences are the container flag and the refine stage inside the C coder. The CPU port drives
  the C coder with the same calls in the same order as the CUDA loop, and the stage takes no new
  input from Python: it reads the row of CNN probabilities that #158's coder already reads in
  full for every pixel, plus a copy of the previous row that the C coder keeps itself.
- A gcc / Linux build of `tcm_row.c`. It was compiled with Apple clang only (arm64 and
  x86-64-v3). The added code is ISO C11 plus standard AVX2 intrinsics, written like the AVX2
  code the file already had; with `-Wall -Wextra -Wpedantic`, clang reports nothing for this file
  that it does not also report for #158's.
- A full run of the plain-torch CPU port (about 7 hours). It was compared on 3 maps only.
- compress.sh starting from the F1 fusion archive.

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

This is far from the 0.0873 expected on a T4, and the reason is not the token coder. Two things
differ from the official evaluation, and this run cannot separate them:

- The frames. The render path inherited from #157 is floating point, and on the CPU it does not
  produce the frames a T4 produces: 0.raw has sha256 `2d7dceea...e75b` here, while #158's README
  reports `e9da9807...` for its Colab T4 runs.
- The evaluator. `evaluate.py --device cpu` decodes the ground truth with PyAV instead of DALI
  and runs SegNet and PoseNet on the CPU.

PR #158's own archive.zip gets the same result under these conditions. Its token stream decodes
to the same 600 maps, and its renderer and carrier sections, rendered here from those maps, give
a 0.raw with the same sha256 (`2d7dceea...e75b`). The evaluator therefore sees the same frames,
the distortion terms are the same, and with 1,477 more bytes its score is 0.1406.

So the run shows that this directory works end to end through `evaluate.sh` and decodes the
right token maps. It says nothing new about the official score, which still rests on the argument
in "expected score".

## timing

The stage makes the C coder about 1.5x slower (1.46x for the AVX2 build under Rosetta, 1.64x on
arm64, 150 maps). #158's official run took 955 s for the whole job, 745 s of it in inflate.sh.
Scaled from those numbers, the stage should add roughly two to three minutes, which leaves the
job around 18 to 19 minutes of the 30-minute limit. Even if all 745 s of inflate.sh were C coder
time, the same factors would put the job at no more than about 1,430 s. This is an estimate, not
a measurement.
