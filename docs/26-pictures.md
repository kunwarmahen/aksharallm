# 26. Making pictures: a picture as integers, and drawing one from a sentence

Everything this repo has generated so far is a sequence of integers: text tokens, codec
codes for speech, the 65 tokens of a game frame. To make it *draw*, a picture first has to
become such a sequence, and that sequence has to turn back into the picture. That is the
**image tokenizer**, the first piece (G0) of the picture line planned in `PLAN.md`. The
second (G1, [below](#from-a-sentence-to-a-picture-g1)) is a transformer that reads "two red
circles" and writes those integers. The rest of the chapter goes the way real image models went:

| step | what it is | best result on the shapes | section |
|---|---|---|---|
| G0 | image tokenizer (VQ) | every picture reads back right | [The tokenizer](#the-tokenizer) |
| G1 | a transformer writes the codes | 89% (after more pictures fixed counting) | [G1](#from-a-sentence-to-a-picture-g1) |
| G2 | flow matching in pixels | 99.2% | [G2](#g2-drawing-by-flow-matching) |
| G3 / G3b | the same in a latent: a VQ latent, then a continuous one | 87.6% / **98.9% at a third of the cost** | [G3](#g3-flow-matching-in-the-latent) |
| G4a | the caption read by our own frozen language model | 99.3%, 99.0% on a phrasing never seen | [G4a](#g4a-reading-a-sentence-2026-11-23) |
| G4b | our own contrastive judge, and scenes that also say size and place | judge agrees with the reader at kappa ~0.9; scenes 91% seen (the autoencoder's ceiling), 85% held out at guidance 3 | [G4b](#g4b-a-judge-that-learned-2026-11-23) |
| G4c | real COCO photos from people's captions | own caption in the top 5 of 1,000: 18% (g1) / 60% (g3), real photos 34%, chance 0.5% | [G4c](#g4c-real-photos-built-2026-11-23) |
| G4c, sharper | a patch discriminator beside the photo autoencoder's pixel loss | drawings keep 68% of real fine detail (was 47%); top 5 at g1 22% (p 0.005) | [Sharper photos](#sharper-photos-built-2026-11-23) |
| G4c, larger | the same recipe at 128×128, same compression and token count | autoencoder top 5 31% (was 26%); drawings sharper but top 5 at g1 18% vs 22% (p 0.025) | [Larger photos](#larger-photos-built-2026-11-24) |
| G5 | eight frames at once: shapes that move as the caption says | every frame right and moved the right way: 86% seen, 87% on circles moving up (never trained), motion 98–100%; a 39M model 95% / 97.5% | [G5](#g5-moving-pictures-2026-11-25) |
| G5b | bouncing shapes: the next frames predicted from the first, against the simulator | two given frames: bounces learned but speed misread, 20% of seen clips within 2 px in every frame; three given 74%; **four given 97%** | [G5b](#g5b-bouncing-shapes-2026-11-27) |
| G5c | collisions: the shapes also bounce off each other, elastically (the exact physics from the pixels: 75% of colliding clips) | learned which way shapes turn (94% of after-collision frames, vs 3% for the bounce-only model) but not exactly: 3.3% of colliding clips within 2 px (walls-only 4.0%), **6.9% at twice the steps**; colliding triangles, never trained, follow in 44–50%; a held-out collision **angle** follows in 91% (the rule transfers); 2× size and 4× data no better than 2× steps. Then the problem was posed as numbers: a state head (10.1%), drawn from its numbers (12.1%), and **find, then carry forward** (a per-patch reader + learned dynamics): **36.0%** of colliding clips drawn within 2 px from k10's numbers (the numbers 39.1%; from true numbers it draws 100%). A contact-only dynamics ties k10; a reader of the given frames' pixels lifts it to **45.3%** (numbers 47.2%; exact physics from its reading 77.7%, past simulator-from-pixels' 74.8%), so the learned dynamics is now the biggest loss; counting collisions 4x in the dynamics' loss looked worse (40.6% drawn), but a second seed of the plain recipe moved 6 points (62.0 vs 55.9% from the true state), more than any recipe gap, so recipe comparisons need several seeds | [G5c](#g5c-collisions-2026-12-01) |

Lessons 29–42 break one piece each: the judge, guidance, the velocity, the latent's scale, a
held-out phrasing, the contrastive targets, the side the padding goes on, the sign of the
adversary, which way is up in a picture, a judge that looks without measuring, a collision
that forgets to ask whether the shapes are approaching, a consensus of several draws
that averages nothing, a state head whose slots may swap shapes from frame to frame, and a
reader allowed to take neighbouring patches.

```mermaid
flowchart LR
    G0["G0 image tokenizer<br/>(built)"] --> G1["G1 a caption to<br/>the codes (built)"]
    G0 --> G3["G3 flow in the<br/>latent (built)"]
    G2["G2 flow matching<br/>in pixels (built)"] --> G3
    G1 --> G4["G4 text to image<br/>(G4a-c built,<br/>sharper photos)"]
    G3 --> G4
    G4 --> G5["G5 short videos<br/>of moving shapes (built)"]
    G5 --> G5b["G5b bouncing shapes:<br/>physics from the first frames (built)"]
    G5b --> G5c["G5c collisions:<br/>shapes bounce off each other (built)"]
```

It is the audio codec of [chapter 21](21-audio.md) turned sideways: strided convolutions
shrink the input, residual vector quantization turns each cell of what is left into a few
integers, and a mirrored decoder paints the input again. The quantizer
(`audio/vq.py`'s `ResidualVQ`) is **imported unchanged**. Its EMA codebooks, first-batch
seeding, dead-code restart and quantizer dropout were written for speech and carry over to
pictures without an edit.

## The pictures, and why they are drawn rather than downloaded

The corpus is the one the vision chapter ([chapter 22](22-vision.md)) already draws: 64×64
pictures of one to four shapes (circle, square or triangle) in one of five colours, on a
near-black background, each made from a description we chose ("three red circles").
8,000 pictures, 98 MB, rendered in seconds. Purple triangles are never drawn; a separate
set of 64 of them is the **held-out combination**.

Drawing them ourselves is what makes the tokenizer **measurable** rather than merely
demonstrable. A reconstruction of a photograph can only be looked at. A reconstruction of
"three red circles" can be checked: does it still show three, still red, still circles?

## Reading a picture back, with no model

`pictures/reader.py` answers that question by rule:

```mermaid
flowchart LR
    I["picture"] --> F["foreground: pixels far<br/>from the background grey"]
    F --> C["colour: nearest of the<br/>5 palette colours, majority"]
    F --> L["connected blobs,<br/>20+ pixels each"]
    L --> N["count"]
    L --> S["shape = how much of its bounding<br/>box a blob fills: square ~1.0,<br/>circle ~0.79, triangle ~0.5"]
```

A learned reader (the vision model) could do this too, but it has its own error rate, and a
tokenizer's mistakes would then be mixed with the reader's. The rule-based reader is
**exact on every original** (all 8,000 and all 64 held-out pictures; a test checks every
count × colour × shape on fresh renders), so whatever it gets wrong on a reconstruction is
the reconstruction's fault. That row, *the originals*, is printed first in every report as
the positive control.

It is also strict in the useful direction: a light blur (σ = 1 pixel) still reads as a
square, a heavy one (σ = 3) reads as a circle, which is exactly what an undertrained
decoder paints (below). A test pins both sides.

## The tokenizer

```mermaid
flowchart LR
    X["64x64x3"] --> E["conv, then 3 x<br/>(res block, 4x4 conv stride 2)"]
    E --> Z["8x8 x 64"]
    Z --> Q["ResidualVQ: 4 codebooks x 512<br/>(the audio quantizer, unchanged)"]
    Q --> I["4 x 8 x 8 = 256 integers"]
    Q --> D["3 x (nearest upsample,<br/>conv, res block)"]
    D --> Y["64x64x3"]
```

| choice | why |
|---|---|
| 4×4 kernels at stride 2 down | every input pixel is covered exactly twice, so no checkerboard of pixels seen once and twice |
| nearest upsample + conv up, not a transposed conv | a stride-2 transposed conv overlaps unevenly and paints a faint checkerboard on flat regions, and a shapes picture is almost all flat region |
| GroupNorm, not BatchNorm | a picture's encoding must not depend on what else is in its training batch (the test checks the encoder in *train* mode, the only mode where BatchNorm would leak) |
| L1 + L2 pixel loss | L2 alone blurs edges, L1 alone is slow to fix a whole region's colour; no LPIPS or adversarial loss, because both need a network that is not ours |
| the latent flattened to 64 positions for `ResidualVQ` | raster order, so the quantizer sees `(B, D, T)` exactly as it did for audio |
| quantizer dropout | each batch uses 1 to 4 codebooks, so every prefix decodes (otherwise "1 codebook" is never trained) |

4.55M parameters. An 8×8 grid of 4 codes from 512 is 256 integers, or 2,304 bits, for a
picture of 98,304 bits. `configs/imgtok-shapes16.yaml` is the same model with two halvings
instead of three: a 16×16 grid, 1,024 integers. The pair asks how much the coarser grid
loses, read back by the reader, before G1 has to model 4× longer sequences.

## What a report says

`python -m aksharallm.pictures report <run>` reconstructs the val pictures at 1, 2 and 4
codebooks and writes `logs/pictures/report-<run>-step<N>.json` plus a gallery of PNG rows
(the original, then each codebook count):

| column | meaning |
|---|---|
| PSNR | pixel error in dB. The usual number and a weak one: most of a shapes picture is background, so a lost shape costs little PSNR |
| count / colour / shape / all three | what the reader sees in the reconstruction, against the description it was drawn from |
| held-out: all three | the same on purple triangles, a combination the tokenizer never saw |
| codebook use | distinct entries used and the effective size (perplexity) per codebook. A codebook of 512 with an effective size of 20 is a 20-entry codebook, and **the loss curve cannot show that** |

Each row keeps its per-picture verdicts, so two reports pair picture by picture:
`pictures compare A.json B.json` prints b-only / a-only and an exact sign test, for the val
pictures and the held-out ones. That is how the 8×8 and 16×16 grids are compared.

### The smoke run, 300 steps on the CPU

Not a result (the real run is 20,000 steps on the card), but it shows what the reader is
for. At step 299 the loss had fallen from 1.54 to 0.053, every codebook was in use (339–359
entries of 512), and the reader said:

| codebooks | PSNR | count | colour | shape | all three |
|---|---|---|---|---|---|
| 1 | 25.3 dB | 96.9% | 100% | 26.6% | 26.6% |
| 4 | 26.0 dB | 95.3% | 100% | 26.6% | 26.6% |

Colour and count were already there; **shape was not**. The gallery showed why: every
square came back as a soft round blob. 26 dB of PSNR says "close"; the reader says "a
quarter of these pictures now show the wrong shape". Held-out purple triangles: 0%.

### The full run, 20,000 steps on the card (2026-11-22)

Both grids trained to the end in about a quarter of an hour each (`imgtok-shapes` 4.55M
parameters, 16 min; `imgtok-shapes16` 1.28M, 14 min). 400 val pictures and the 64 held-out
purple triangles, reports from the best checkpoints:

| grid | codebooks | numbers / picture | PSNR (val) | all three (val) | PSNR (held out) | all three (held out) |
|---|---|---|---|---|---|---|
| 8×8 | 1 | 64 | 56.1 dB | 100% | 41.3 dB | 95.3% |
| 8×8 | 2 | 128 | 62.1 dB | 100% | 44.3 dB | 100% |
| 8×8 | 4 | 256 | 63.5 dB | 100% | 46.4 dB | 100% |
| 16×16 | 1 | 256 | 60.2 dB | 100% | 53.3 dB | 100% |
| 16×16 | 4 | 1,024 | 66.7 dB | 100% | 55.1 dB | 100% |

Every codebook is in use (495–511 of 512 entries, effective sizes 38–146). Paired picture by
picture at 4 codebooks the two grids disagree on **nothing** (0 / 0, val and held out), so the
coarser grid loses nothing the reader can see, and G1 models the 8×8 one. The held-out PSNR
is ~15 dB lower than val: purple triangles are reconstructed less exactly, but at one
codebook only three of 64 are misread (their colour), and at two none are.

## Run it

```bash
# G0, the tokenizer
python -m aksharallm.vision corpus                      # data/vision/shapes (seconds), if missing
python -m aksharallm.pictures read                      # the reader on the corpus: must be 100%
scripts/audio.sh imgtok-shapes                          # train (the non-text launcher)
python -m aksharallm.pictures report imgtok-shapes      # ladder + held-out + gallery
python -m aksharallm.pictures reports                   # every report, one line each
python -m aksharallm.pictures compare logs/pictures/report-imgtok-shapes-stepN.json \
    logs/pictures/report-imgtok-shapes16-stepM.json

# G1, a caption to a picture
python -m aksharallm.pictures codes imgtok-shapes --books 2     # data/pictures/codes-imgtok-shapes
# ...or the 64,000-picture corpus the counting fix trains on (docs/26 § Fixing count)
python -m aksharallm.vision corpus --out data/vision/shapes64k --images 64000
python -m aksharallm.pictures codes imgtok-shapes --books 2 --corpus data/vision/shapes64k \
    --out data/pictures/codes-imgtok-shapes-64k
scripts/audio.sh imggen-shapes64k-pos-long                      # the best G1 so far

# G2, flow matching in pixels (same 64k corpus)
scripts/audio.sh flow-shapes
python -m aksharallm.pictures gen-report flow-shapes --guidance 3 --k 32   # --steps N to vary
python -m aksharallm.pictures draw flow-shapes "three purple triangles"
scripts/audio.sh imggen-shapes                                  # train (encodes the codes if missing)
python -m aksharallm.pictures draw imggen-shapes "two red circles" --guidance 3
python -m aksharallm.pictures gen-report imggen-shapes --guidance 3   # all 60 captions, judged
python -m aksharallm.pictures gen-compare A.json B.json               # paired per drawing

# G4c, real photos (COCO 2017: the three archives into data/coco/raw/ first)
python -m aksharallm.pictures coco                              # data/vision/coco64 (+ coco64-val), ~2 min
scripts/audio.sh ae-coco && scripts/audio.sh clip-coco && scripts/audio.sh flow-coco
python -m aksharallm.pictures coco-report flow-coco --clip clip-coco --guidance 3
python -m aksharallm.pictures coco-compare A.json B.json        # same captions, paired

# G4b, our own contrastive model, and captions that say size and place
python -m aksharallm.pictures scenes                            # data/vision/scenes64k (+ -holdout)
scripts/audio.sh clip-shapes                                    # small: CPU is fine (CUDA_VISIBLE_DEVICES=)
python -m aksharallm.pictures clip-calibrate clip-shapes        # the none-fits floor (1% of clean originals)
python -m aksharallm.pictures clip-report clip-shapes           # beside the reader, originals
python -m aksharallm.pictures clip-report clip-shapes --through ae-shapes   # damaged pictures
python -m aksharallm.pictures gen-report imggen-shapes-gpu --clip clip-shapes
scripts/audio.sh ae-scenes && scripts/audio.sh flow-text-scenes
python -m aksharallm.pictures gen-report flow-text-scenes --guidance 1 --clip clip-shapes
```

`scripts/audio.sh` is the launcher for every run whose config is not a text model; it reads
the `picture:` section, renders the corpus if missing, checks the reader on 500 pictures
before spending the card, and publishes the same pid/meta/log contract as every launcher, so
`scripts/stop.sh`, the scheduler and the dashboard's Start drive it unchanged.

In the portal: **Pictures** (under *Reach further*) shows every report with the originals'
row first, the gallery, a paired comparison of two reports, and the jobs (a report, on the
CPU, the reader check, encoding the corpus for G1, a G1 report), each with its CLI command
printed. For G1 it has **Draw**: pick the three words and a guidance, and it draws on the CPU
in a second or two, each picture bordered green or red by the reader's verdict; and **Every
caption, judged**, with the held-out captions first in the gallery.

## From a sentence to a picture (G1)

The tokenizer turns out to be solved on this corpus (the full run, 20,000 steps): every val
picture and every held-out purple triangle reads back right at 4 codebooks, and **one codebook
is already enough for 100% of the val pictures** (56 dB), with 95% on the held-out ones. So G1
models the first **two** codebooks: 64 cells × 2 = 128 codes a picture, all 100% when read back.

G1 is the next-token transformer of [chapter 4](04-model.md), imported unchanged. A picture is
written as a sequence after its caption:

```mermaid
flowchart LR
    W["three red circles"] --> S["[three] [red] [circles] [IMG]"]
    S --> T["transformer<br/>(model/transformer.py, unchanged)"]
    T --> C["128 codes, one at a time:<br/>cell 0 book 0, cell 0 book 1, cell 1 book 0, ..."]
    C --> D["tokenizer's decoder (G0)"]
    D --> P["picture"] --> R["reader: right count,<br/>colour, shape?"]
```

| choice | why |
|---|---|
| one vocabulary: 3 specials + 15 words + 2 × 512 codes | a code from book 1 is a different id from the same number in book 0, so the model always knows which codebook a slot holds |
| position-major order (each cell's two codes together) | the second code refines the first, so it comes straight after it; codebook-major would ask for all 64 refinements before the model has seen any |
| the slot mask in the sampler | at each step only one codebook's 512 ids are legal; the sampler sets the rest to −∞. Training has no mask, so a model that had not learned the layout would show it in the loss |
| loss on codes only | the caption and the IMG marker carry no loss, so the val loss is cross-entropy **per code** (step 0 reads ln 1042 = 6.95, uniform over the whole vocabulary; ln 512 = 6.24 is a model that has learned only which codebook each slot holds) |
| words from the corpus's constants, not its captions | "purple" and "triangles" are words although no picture shows both |
| 10% of captions dropped to `NULL` | the same model then also draws with no caption, which is what guidance needs |

### Guidance

**Classifier-free guidance** is the knob every text-to-image system has. At each sampling step
the model is run twice, with the caption and with `NULL`, and the logits are pushed away from
the captionless ones:

```
logits = uncond + w * (cond - uncond)
```

`w = 1` is the model as trained, `w = 0` ignores the caption, and `w > 1` exaggerates whatever
the caption changes. In a diffusion model the same line is applied to the predicted noise;
here it is applied to the next code's logits. Both halves share one KV cache (2B rows, the
same length).

### How a drawing is scored

`pictures gen-report <run>` draws `k` pictures for each of the **60 captions** the words can
make (4 counts × 5 colours × 3 shapes), reads every one, and reports:

| column | meaning |
|---|---|
| seen / held out | the 56 captions with training pictures, and the 4 purple-triangle captions with none |
| count / colour / shape / all three | the reader's verdict against the caption |
| copies | drawings identical, code for code, to a training picture: memory, not drawing |
| variety | distinct pictures among one caption's `k`: what guidance trades for obedience |

Every (caption, sample) keeps its verdict, and sampling is seeded, so two reports (two guidance
settings, two checkpoints) pair drawing by drawing: `pictures gen-compare A.json B.json`.

### Measured: the first run (2026-11-22)

`imggen-shapes`, 5.09M parameters, 8,000 steps of 64 pictures, trained **on the CPU** (the
launcher refused to share the card with a queued run; ~2–3 s/step, 4 h). Step 0 read 6.99
against ln 1042 = 6.95.

**The val loss and the drawings disagree.** Val loss bottomed at **1.946 at step 2,000** and
then rose steadily to 2.52 at step 7,999 while the training loss kept falling: on likelihood,
7,600 pictures are memorised by 5M parameters. But the drawings did not get worse. Paired on
the same 480 drawings, step 2,000 and step 7,999 are indistinguishable (guidance 3: 83 vs 84
discordant, p 1.0; guidance 1: p 0.50), and neither copies a single training picture. Val
loss scores every possible picture; the sampler only ever visits the likely ones.

Every number below is from `ckpt_best.pt` (step 2,000), 8 drawings per caption (32 where
marked), seed 0:

| guidance | captions | n | count | colour | shape | all three | copies |
|---|---|---|---|---|---|---|---|
| 1 (none) | seen | 1,792 | 68.8% | 98.0% | 98.7% | **66.2%** | 0% |
| 1 (none) | held out | 128 | 68.8% | **35.2%** | 94.5% | **21.9%** | 0% |
| 3 | seen | 1,792 | 65.2% | 98.9% | 94.9% | **62.0%** | 0% |
| 3 | held out | 128 | 57.0% | **84.4%** | 90.6% | **43.0%** | 0% |
| 5 | seen | 448 | 47.5% | 98.0% | 79.7% | 36.8% | 0% |
| 5 | held out | 32 | 37.5% | 87.5% | 84.4% | 21.9% | 0% |

(32 per caption for guidance 1 and 3; variety is 100% everywhere: no caption ever drew the
same picture twice.)

**Guidance is what makes the unseen combination purple.** Without it, "three purple triangles"
comes out as triangles of the right shape in the *wrong* colour: of 128 held-out drawings, 45
are purple, 47 red, 21 blue and 14 yellow, and some single pictures mix two colours, which no
training picture ever does. The word "triangle" pulls towards the colours triangles were seen
in. Guidance exaggerates what the caption changes, and "purple" is part of that, so at
guidance 3 colour rises to 84% and the held-out score doubles, **21.9% → 43.0% (44 drawings
better, 17 worse, p 0.0007)**. It costs a little on captions the model knows, **66.2% → 62.0%
(330 better, 406 worse, p 0.006)**, and guidance 5 breaks shapes (seen 36.8%). That is the
trade every text-to-image system makes with this knob, measured exactly: obedience on the
unfamiliar against fidelity on the familiar.

**Count is the bottleneck.** Colour and shape are 94–99% on seen captions; count is 65–69%,
and its errors are almost all off by one in either direction (guidance 1, 32 per caption: asked for three, 113 drew two,
65 drew four). Counting needs the whole picture at once rather than one region, which is the
same order the vision model learned in (colour, then shape, counting last; chapter 22).


### Fixing count: four arms, one key apart (2026-11-22)

Two hypotheses for why count lagged. **Not enough pictures**: 7,600 pictures for 56 captions is
~136 each, the model memorised them by step 2,000 (val loss rose for the next 6,000 steps), and
counting is the attribute that needs the most examples, because it is a property of the whole
picture rather than of any one region. **No sense of where**: RoPE gives the transformer only a
1-D distance along the sequence, and two codes four steps apart in raster order may be side by
side or on different rows. The fix for the second is a learned *slot embedding*, row + column +
codebook of the code about to be written, added to each input (`picgen.pos2d`,
`PicGenTransformer`, a subclass that leaves `Transformer` untouched). A free check first:
lowering the sampling temperature to 0.4 moved count from 66% to 70%, so the fix had to be in
training.

The bigger corpus is `vision corpus --images 64000` with the same seed, so its first 8,000
pictures **are** the original corpus (checked byte for byte) and the reader is exact on all
64,000. All four arms trained on the GPU, 8,000 steps of 64, same seed, ~3 minutes each
(`logs/queue/g1-count.sh`); `test_the_counting_arms_are_each_one_key_from_the_control` pins
the configs. Final checkpoints, 32 drawings per caption, paired per drawing:

| arm | val (best / final) | seen: count | seen: all | held out: all (g1) | held out: all (g3) |
|---|---|---|---|---|---|
| control, 8k pictures | 1.945 / 2.677 | 65.6% | 63.8% | 14.8% | 48.4% |
| + slot embedding | 1.925 / 2.621 | 67.9% | 67.1% | 35.9% | 45.3% |
| 64k pictures | 1.280 / 1.280 | 83.4% | 83.2% | 68.8% | 67.2% |
| 64k + slot embedding | 1.261 / 1.261 | **86.3%** | **86.0%** | **74.2%** | 71.9% |

(seen columns at guidance 1; colour and shape are ≥ 98% on seen captions in every arm.)

* **More pictures is the fix.** Control → 64k: seen 63.8% → 83.2% (526 drawings better, 179
  worse, p 2e-40), the unseen purple triangles 14.8% → 68.8% (74–5, p 8e-17). The val loss no
  longer turns upward: best and final are the same number, so 8,000 steps under-trains it.
* **The slot embedding helps a little, every time.** +3 points on seen captions at 8k (372–314,
  p 0.03) and at 64k (241–190, p 0.016); its held-out gains are not significant at 64k
  (32–25, p 0.43). A small, real effect on top of the data, not instead of it.
* **The count errors changed shape.** The control mostly drew *too few* (asked minus drawn:
  +1 in 518 drawings, −1 in 129); the 64k + slot model errs both ways and rarely (142 / 120).
* **With enough pictures, guidance is no longer what draws the unseen combination.** At 8k,
  guidance 3 lifted the purple triangles 14.8% → 48.4% (49–6). At 64k + slot it does nothing
  for them (74.2% → 71.9%, p 0.79) and costs 3 points on seen captions (205–266, p 0.006): the
  model already binds "purple" to the triangles without being pushed. Guidance was
  compensating for a model that had not learned the words well enough.
* Copies stay at 0–0.3%, variety at 100%.

**And longer.** Because the 64k arms were still improving at 8,000 steps, the winning arm ran
again for 30,000 (`imggen-shapes64k-pos-long`, 11 minutes): val 1.261 → **1.125**, seen
captions **89.0%** at guidance 1 (count 89.1%; paired against the 8,000-step arm 195–143,
p 0.006), the purple triangles 70.3% (g1) / 77.3% (g3), not different from the shorter run
(p 0.58). What is left of the counting error grows with the number: asked for one shape it
draws one 98% of the time, two 92%, three 86%, four 80%, and it now errs almost only by drawing
one too few. From the first run to this one, count went **65.6% → 89.1%** and the never-seen
combination **14.8% → 70.3%** without guidance. It is the model the portal's Draw now picks
first (the newest checkpoint).

## G2: drawing by flow matching

G1 writes a picture one code at a time. **G2 starts from pure noise and moves the whole picture
towards a drawing**, in 50 small steps, steered by the caption at every one: the way Stable
Diffusion 3, Flux and the Veo/Sora family generate. It works in pixels (the latent version is
G3), on the same 64,000 pictures, and is scored by the same reader on the same 60 captions,
so G1 and G2 compare drawing for drawing.

```mermaid
flowchart LR
    N["noise<br/>x0 ~ N(0, I)"] -->|"50 Euler steps<br/>x += v / 50"| P["picture x1"]
    subgraph step["one step at time t"]
        X["x_t (noisy picture)"] --> T["transformer, causal: false<br/>[time] [3 words] [256 patches]"]
        T --> V["velocity v<br/>(where to move each pixel)"]
    end
```

**The training rule is four lines** (`pictures/flow.py`, `flow_loss`):

```
x0 ~ N(0, I)                     noise
x_t = (1 - t) x0 + t x1          a straight line from noise (t = 0) to a training picture (t = 1)
target = x1 - x0                 the direction along that line: its velocity
loss = | model(x_t, t, caption) - target |^2
```

This is **flow matching** (rectified flow). There is no noise schedule to tune (DDPM's betas and
alphas), and because the paths are straight, drawing takes tens of steps instead of a thousand.
Times are drawn from a logit-normal (as Stable Diffusion 3 does): most training happens where
the picture is half formed, which is where the decisions are.

**The model is the same transformer a third time.** A picture is cut into 16×16 patches of 4×4
pixels; each patch becomes a token (plus a row and column embedding), and the time step and
the three caption words become four more tokens in front. `model/transformer.py` runs over
them unchanged with `causal: false` (every patch sees every other patch, as in masked
diffusion, chapter 20), and a linear head reads a velocity off each patch's hidden state. The
caption enters **in context**, as tokens, not through a new kind of block (DiT's adaLN): the
transformer is told nothing. The config says so in a new key, `embeds_only: true`, because a
bidirectional model with no mask token used to be refused as having nothing to train on, and
here the objective is outside it.

| choice | why |
|---|---|
| straight paths, predict velocity | the simplest objective that samples in few steps; the loss is a plain MSE |
| output layer initialised to zero | step 0 predicts zero velocity, so the first loss is a known number, 1 + mean(x1²) ≈ 1.72 here |
| logit-normal times | little training at t ≈ 0 (pure noise) and t ≈ 1 (finished picture), where there is nothing to learn |
| fixed seed for val | val uses the same pictures, noise and times every time, so "best" is never the kindest noise |
| guidance on velocities | `v = v_uncond + w (v_cond − v_uncond)`, the same line as G1's, on a different quantity |
| copies and variety through the tokenizer | drawn pixels are encoded by G0 and checked against the training pictures' codes, exactly as G1's drawings are |

`pictures/drawer.py` is one door for both models: `draw`, `gen-report` and the portal's Draw
panel load a G1 or a G2 checkpoint the same way, and `gen-compare` pairs a G2 report against a
G1 one when they drew the same captions with the same k and seed.

### Measured: G2 against G1 (2026-11-22)

`flow-shapes`, 14.5M parameters, 30,000 steps of 64 pictures on the GPU in 56 minutes (0.17
s/step beside another run, 0.08 alone). Step 0 read 1.716 (zero velocity, as predicted); val
fell to **0.0047** and never turned upward. During training (2 drawings per caption, guidance
3) the score went 56% → 83% → 68% → 98% → 99% → 100% at steps 5k–30k.

On the same 60 captions, 32 drawings each, same seed, against the best G1
(`imggen-shapes64k-pos-long`, same 64,000 pictures, same 30,000 steps):

| model | guidance | seen: count | seen: all three | held out: all three | copies |
|---|---|---|---|---|---|
| G1 (codes, one at a time) | 1 | 89.1% | 89.0% | 70.3% | 0% |
| **G2 (flow matching, pixels)** | 1 | **99.2%** | **99.2%** | **100%** | 0% |
| G1 | 3 | 86.4% | 84.5% | 77.3% | 0% |
| **G2** | 3 | 99.1% | 99.1% | 100% | 0% |

Paired drawing by drawing at guidance 1: seen **197 better, 13 worse (p 2e-43)**, the purple
triangles **38 better, 0 worse (p 7e-12)**. Colour and shape are 100% everywhere, count 99%,
every one of the 128 held-out drawings is right, no drawing is a copy of a training picture,
and no caption ever drew the same picture twice. Guidance changes nothing (99.2% vs 99.1%):
the model already obeys the words.

**Why G2 counts where G1 could not.** G1 commits to the top-left cell first and can never take
it back; by the time it learns there should have been one more triangle, the cells where it
could go are written. G2 decides the whole picture together and revises it at every step:
"how many shapes are there" is a question about the picture as a whole, and every step of G2
looks at the picture as a whole.

**How few steps it needs** (guidance 1, 8 per caption):

| Euler steps | 2 | 5 | 10 | 25 | 50 |
|---|---|---|---|---|---|
| seen: all three | 40.0% | 94.9% | 98.0% | 99.1% | 99.2% |
| held out: all three | 9.4% | 87.5% | 96.9% | 100% | 100% |

Straight paths are what make this possible: 10 steps give 98%, where DDPM-style diffusion
needs hundreds. G2's drawing costs 50 forward passes of a 14.5M model; G1's costs 128 passes of
a 5M one, so the two are within a factor of about two in compute per picture.

The shapes corpus is now solved by G2. What it cannot show is detail, texture or real
captions; that is what G3 (the same thing in G0's latent, far cheaper per step) and G4 (real
text, real pictures) are for.

## G3: flow matching in the latent

G2 works on 12,288 numbers a picture. Most of them are predictable from their neighbours (a
pixel inside a red square is red), so every real image model, Stable Diffusion, Flux and Veo
included, works in a smaller space and lets a decoder paint the pixels. G3 does exactly that
with what this chapter already has: G0's encoder gives an **8×8×64 latent** (4,096 numbers),
G2's flow model draws one of those instead of a picture, and G0's decoder paints it.

```mermaid
flowchart LR
    N["noise<br/>8x8x64"] -->|"50 Euler steps,<br/>64 tokens each"| Z["latent"]
    Z --> D["× std + mean<br/>(undo the normalising)"]
    D --> S{"snap?"}
    S -->|no| DEC["G0's decoder"]
    S -->|yes| Q["re-quantize onto<br/>the codebooks"] --> DEC
    DEC --> P["64x64 picture"] --> R["reader"]
```

Nothing new is trained except the flow model: `pictures/flow.py` with `space: latent`,
`patch: 1`, `channels: 64` (one token per latent cell, 64 tokens against G2's 256), the same
width, depth, steps, schedule and seed as G2 (`configs/flow-latent-shapes.yaml`, one block
apart from `flow-shapes.yaml`).

Three decisions in `pictures/latents.py`:

| decision | why |
|---|---|
| the latent is `q`, the quantized sum at all 4 codebooks, not the encoder's raw `z` | the decoder only ever saw `q`; `z` is a point it was never trained to paint |
| normalised per channel, statistics from the training split | flow matching starts from unit-variance noise; a latent whose channels range from 0.1 to 0.5 in scale would make the straight line mostly a change of scale. The mean and std go into every checkpoint |
| optional **snap** before decoding | re-quantizing a drawn latent onto the codebooks removes small off-grid errors the decoder never saw; measured both ways |

The round trip is checked before anything trains: the 300 val latents, mapped back and decoded,
read 100% right (with or without snapping). Decoded **without** mapping them back, the same
latents read 62% right, which is the silent bug lesson 32 plants.

`pictures latents imgtok-shapes --corpus data/vision/shapes64k` writes the corpus (524 MB of
float16, 5 minutes on the CPU); `scripts/audio.sh flow-latent-shapes` encodes it if missing.

### Measured: G3 against G2 (2026-11-22)

`flow-latent-shapes`, 14.5M parameters (the same transformer as G2), 30,000 steps, run on the
card with the hybrid paused. **16 minutes**, 0.030–0.037 s/step against G2's 0.083 alone: 64
tokens instead of 256 makes every step ~2.5× cheaper. Val (fixed noise, in normalised latent
units, so not comparable with G2's pixel val) 0.110 → 0.0386, still falling at the end.

32 drawings per caption, paired with G2 on the same captions and seed:

| model | guidance | seen: count | seen: all three | held out: all three | copies |
|---|---|---|---|---|---|
| G2 (pixels) | 1 | 99.2% | **99.2%** | **100%** | 0% |
| G3 (latent) | 1 | 87.7% | 87.6% | 79.7% | 0.7% |
| G3, snapped | 1 | 87.7% | 87.6% | 78.9% | 0.8% |
| G3 | 3 | 85.4% | 85.3% | 74.2% | 1.2% |

Paired at guidance 1: G2 is right where G3 is wrong 216 times, the reverse 8 (p 1e-53); on the
purple triangles 26 to 0 (p 3e-8). **Colour and shape survive the move to the latent (≥ 99.8%);
count does not.** It is 96% for one shape and 80% for four, and the gallery shows why: G3 now
and then puts two shapes **touching**, which no training picture does (the corpus spaces them on
a grid), and the reader rightly sees one blob. Its count errors go both ways (one too many in
159 drawings, one too few in 84). Snapping to the codebooks changes nothing; guidance 3 hurts.

The likeliest reason is resolution: a latent cell covers 8×8 pixels, so G3 decides where a
shape goes on a 64-cell grid, where G2 decides on 256 cells of 4×4 pixels, and a misplaced cell
is a shape eight pixels out. The copies (0.7%) are all one-square captions, which have only
about two hundred possible layouts; identical code grids there are coincidence, not memory.

So the trade is the one latent models make, measured: **~2.5× cheaper per step for a loss in
placement precision**, at the same number of steps.

### Is it the latent's resolution? No (2026-11-22)

The obvious test of "8×8 cells are too coarse" is the 16×16 tokenizer, `imgtok-shapes16`, which
is already trained and reconstructs every picture perfectly (G0). Two arms on its 16×16×64
latent, each one config block from G3 (`configs/flow-latent16p2-shapes.yaml`,
`flow-latent16-shapes.yaml`; same width, depth, steps, schedule and seed):

| arm | latent | tokens | 30k steps | seen: count | seen: all three | held out |
|---|---|---|---|---|---|---|
| G2 | pixels, 12,288 numbers | 256 | ~42 min | 99.2% | **99.2%** | **100%** |
| G3 | 8×8×64, 4,096 numbers | 64 | 16 min | 87.7% | **87.6%** | **79.7%** |
| G3-16, 2×2 cells per token | 16×16×64, 16,384 numbers | 64 | 16 min | 52.3% | 51.4% | 32.0% |
| G3-16, 1 cell per token | 16×16×64, 16,384 numbers | 256 | 44 min | 50.8% | 50.3% | 27.3% |

The finer latent is **far worse**, not better (G3 against either arm: 748–99 and 761–92 drawings,
p < 1e-120), and the two 16×16 arms are the same as each other (358–378, p 0.48): four times the
tokens bought nothing. The drawings are clean, crisp shapes of the right colour and kind in the
wrong number, with errors both ways (asked for three: two, four, five).

So the explanation in the previous section was wrong, or at least not the main thing. What the
numbers do say:

* **A latent that reconstructs perfectly is not automatically one a generator can learn.** Both
  tokenizers decode every picture right. The 16×16 one is shallower (two halvings, 1.28M
  parameters against 4.55M) and its latent holds *more* numbers than the picture (16,384 against
  12,288), so it is less a summary of the picture than a re-encoding of its pixels.
* **It is not the token count**, since 64 and 256 tokens score the same on it, and not raw size
  alone, since G2 draws 12,288 pixel values with 256 tokens at 99%.
* Every latent here is a sum of four codebook vectors, so its values cluster rather than vary
  smoothly the way pixels do; a flow learns a smooth path to a target, and a clustered target
  may be what makes the bigger latent hard. That is a hypothesis, not a measurement.

This is why real latent models do not use a plain VQ tokenizer's latent: Stable Diffusion's
autoencoder is trained with a small KL penalty that keeps its latent smooth and roughly
Gaussian, precisely so that a diffusion model can learn it. The next section is that experiment.

### A latent made to be learned: G3b (2026-11-22)

`pictures/autoencoder.py` keeps the tokenizer's encoder and decoder and replaces the codebooks
with a **Gaussian latent**: the encoder predicts a mean and a log variance per latent number,
training decodes a sample (mean + spread × noise), and a small KL term (weight 1e-3) pulls every
latent towards a unit Gaussian. The latent is **8×8×8 = 512 numbers**, against the VQ latents'
4,096 and 16,384. For drawing, the latent is the encoder's mean.

```mermaid
flowchart LR
    X["picture"] --> E["encoder<br/>(the tokenizer's)"] --> M["mean, log variance<br/>8x8x8"]
    M -->|"training: mean + spread x noise<br/>drawing: the mean"| Z["latent"]
    Z --> D["decoder<br/>(the tokenizer's)"] --> Y["picture"]
    M -.->|"KL to N(0, 1), weight 1e-3"| K["keeps the latent smooth"]
```

`ae-shapes` trained in 16 minutes and reconstructs **100%** of the val pictures and of the
held-out purple triangles (56 dB). Three of its eight channels carry almost nothing (spread
0.02 against 0.4–0.7): the KL term turned them off, which the decoder ignores. Then G3's flow
model, unchanged, on its latent (`flow-ae-shapes`, one block from `flow-latent-shapes`; copies
are still checked with the VQ tokenizer's codes, `flow.score_tokenizer`):

| model | what it draws | numbers | 30k steps | seen: all three | held out |
|---|---|---|---|---|---|
| G2 | pixels | 12,288 | ~42 min | 99.2% | 100% |
| G3 | VQ latent, 8×8×64 | 4,096 | 16 min | 87.6% | 79.7% |
| G3 | VQ latent, 16×16×64 | 16,384 | 16–44 min | ~51% | ~30% |
| **G3b** | **continuous latent, 8×8×8** | **512** | **15.5 min** | **98.9%** | **97.7%** |

G3b against G2, paired: 13 better, 18 worse on seen captions (**p 0.47, a tie**), 0–3 on the
held-out ones (p 0.25); against G3: 220–17 (p 4e-46). Colour, shape and count are all ≥ 97.7%,
no copies, every drawing different.

**So the explanation holds**: the VQ latents were hard because of what they were, not how big.
A smooth latent made for the purpose, a twenty-fourth the size of the picture, draws as well as
the pixels at a third of the cost, which is the whole case for latent diffusion. This
autoencoder is what G4 (real sentences and photos) will build on.

## G4a: reading a sentence (2026-11-23)

Every model so far read exactly three words from a vocabulary of fifteen. A text-to-image
model reads a sentence. G4a keeps G3b (the flow model on the continuous latent) and changes
only how the caption gets in: a **frozen language model of our own** reads it, the way Imagen
reads its prompt with T5 and Stable Diffusion with CLIP's text model.

```mermaid
flowchart LR
    S["'a picture of two red circles'"] --> TOK["tiny's tokenizer"] --> LM["tiny, 13.8M<br/>(frozen, never trained here)"]
    LM --> H["12 vectors of 384<br/>(final hidden states, zero-padded)"]
    H --> P["linear projection"] --> F["G3b's flow model:<br/>[time] [12 caption vectors] [64 latent cells]"]
    F --> D["the autoencoder's decoder"] --> PIC["picture"]
```

`tiny` is the TinyStories model of Phase 1. It has never seen these pictures, and nothing in
it is trained: `pictures/text.py` runs it once per distinct sentence and caches the vectors.
The flow model learns a projection from its 384-wide vectors to its own width, and nothing
else changes (`configs/flow-text-shapes.yaml` is `flow-ae-shapes.yaml` plus four text keys).

**The sentences** (`pictures/phrases.py`) are ten phrasings of every caption, used in
training at random ("a picture of two red circles", "2 red circles", "two circles, all red",
"red circles, two of them", "there are two red circles", "two circles coloured red", "an image
showing …", "… on a dark background", "draw …"), and **two phrasings never used in training**:
"show me two red circles" and "two circles in red". That is a second held-out axis beside the
purple triangles. Reports pass the facts each sentence was made from, so the reader is never
checked against a parsed caption (`gen-report --phrasing NAME`; two phrasings are paired with
`gen-compare --by-fact`).

**Measured** (`flow-text-shapes`, 30,000 steps, 16 minutes on the card; 32 drawings per fact,
guidance 1, the same seed throughout):

| caption said as | seen: all three | held out (purple triangles) |
|---|---|---|
| G3b, three fixed words | 98.9% | 97.7% |
| **G4a**, the same three words | **99.3%** (vs G3b 19–12, p 0.28) | 97.7% |
| G4a, "a picture of …" (trained) | 99.5% | 98.4% |
| G4a, "… , N of them" (trained) | 99.2% | 98.4% |
| G4a, digits "2 red circles" (trained) | 99.5% | 98.4% |
| G4a, "two circles in red" (**never trained**) | 99.0% (vs three words 8–14, p 0.29) | 99.2% |
| G4a, "show me two red circles" (**never trained**) | 97.4% (8–42, p 1e-6) | 95.3% |

Reading through a frozen language model costs nothing against three fixed words; every
training phrasing scores the same; one new phrasing scores the same and the other loses two
points, a real but small cost of an imperative it never saw. In the portal a G4 model takes
any sentence: "could you paint three yellow squares please", a phrasing nowhere in training,
drew 4 of 4 right. A sentence with no count, colour or shape in it ("a happy dog") is drawn
(as shapes, which is all it knows) and shown unjudged.

What this does **not** show yet: understanding beyond these three attributes. Every sentence
here still names exactly one count, one colour and one shape. G4b (our own CLIP-style scorer)
and G4c (real photos and captions) are where that gets tested.

## G4b: a judge that learned (2026-11-23)

Everything above was scored by the reader, which is exact only because we drew the pictures.
Photos (G4c) have no such judge. Real image models are scored by a **contrastive** model that
has learned which captions go with which pictures: OpenAI's CLIP, and the scores built on it.
G4b trains one of our own, and earns it trust the only way a learned judge can: by agreeing
with the exact one, picture by picture, where both apply.

```mermaid
flowchart LR
    P["picture"] --> V["ViT (docs/22)<br/>mean of 64 patches"] --> A["128 numbers,<br/>unit length"]
    C["caption"] --> T["tiny, frozen"] --> H["one masked layer,<br/>masked mean"] --> B["128 numbers,<br/>unit length"]
    A --> S["cosine"]
    B --> S
    S --> Q["which caption, of all<br/>the corpus can say,<br/>is this picture's?"]
    Q --> K["compared with the reader:<br/>agreement and kappa"]
```

**The loss counts every caption of the same fact as a match.** CLIP's loss is a cross-entropy
over the batch in both directions, with picture *i* matching caption *i* only. With 60 shapes
facts (or 270 scene facts) a batch of 128 repeats facts, often in different phrasings, and the
diagonal would push two pictures of "two red circles" apart. `clip.clip_loss` spreads each
row's target over every row with the same fact; with one match per row it is CLIP's loss
exactly. [Lesson 34](lessons/34-contrastive.md) puts the diagonal back.

**The score it gives** (`own_clip` in a report, `pictures gen-report --clip clip-shapes`): a
drawing counts as right when, of every caption its corpus can say in canonical wording (60 or
270), the one it was drawn for is the closest. Beside it, per picture, the reader's verdict, and
how often the two agree, with Cohen's kappa (agreement beyond what their two rates would give by
chance: 1 always, 0 a coin). It is our feature space, so it is not CLIPScore and not FID.

### Captions that say more: scenes

The second half of G4b is a corpus whose captions say two more things, the two that real
text-to-image models are known to get wrong (`pictures/scenes.py`, `pictures scenes`):

    two big red circles on the left
    one small blue square in the middle

1–3 shapes in one column of the same 3×3 grid, small (half-size 4.8 px) or big (7 px). The reader
gained two readings (`size_of`: the blob's bounding box across, 12 px between the two;
`where_of`: the column every blob's centre is in, else "spread") and is exact on 10,800 renders
of all 270 facts; `judge` checks only what a fact names, so shapes facts are judged exactly as
before. **Two combinations are never drawn in training**: purple triangles, and **circles on
the right**, the held-out combination of the new attribute (circles everywhere else, other
shapes on the right). The ten phrasings say size with the shape word and the place at the end
("two big circles, all red, on the left"); for a shapes fact they give exactly G4a's strings.

`ae-shapes`, trained only on shapes, reads scenes back right 91% of the time (small circles
come back square-ish), so the scenes flow model gets its own autoencoder, `ae-scenes`, then
`flow-text-scenes` (G4a's recipe on it, `text_len` 16).

### Measured: our judge against the reader (2026-11-23, CPU)

`clip-shapes`: 2.4M trainable parameters (ViT 192×4, a one-layer text head over frozen `tiny`),
batch 128, 3,000 steps, **19 minutes on the CPU** (~2 s/step while the text cache filled, then
0.3–1 s). Best checkpoint at step 2,750. Its closest caption is the picture's own on:

| pictures (known facts) | n | reader | our model | agree | kappa |
|---|---|---|---|---|---|
| shapes, val originals | 512 | 100% | **100%** | 100% | – |
| scenes, val originals | 512 | 100% | **100%** | 100% | – |
| purple triangles (never in training) | 64 | 100% | **100%** | 100% | – |
| scenes held out: purple triangles, circles on the right | 128 | 100% | **100%** | 100% | – |
| G1 `imggen-shapes-gpu` drawings (8 per caption, all 60 captions) | 480 | 60.4% | 63.7% | **95.4%** | **0.90** |
| G1 `imggen-shapes64k-pos-long` drawings | 480 | 88.5% | 90.8% | **97.7%** | **0.88** |
| G4a `flow-text-shapes` drawings | 480 | 99.8% | 100% | 99.8% | (one disagreement) |
| scenes through `ae-shapes` (damaged) | 512 | 91.4% | 97.3% | 90.2% | **0.10** |

On a held-out phrasing ("show me …") it is 99.4–100% on originals, so it reads sentences the way
G4a does. Kappa is blank where every verdict is "right": with no wrong pictures there is
nothing to agree about beyond chance.

**Where they disagree, it is almost always the model accepting what the reader rejects** (19
against 3, 10 against 0, 1 against 0 on the three drawing sets), and every one of those on the G1
drawings is **five or six shapes drawn for "four"**. That is not a slip; it is what a
closed-set judge is. It answers "which of these captions fits best?", and no caption it is
offered says "five", so "four" is the best fit. It cannot say "none of these". CLIP-style
scoring has the same limit, which is why a count it was never offered is the place to distrust
it.

**On damaged scenes the two judges part ways (kappa 0.10)**, and looking at the pictures shows
why: `ae-shapes` repaints small squares with rounded tops (the reader, by bounding-box fill,
calls them circles; the model still calls them squares) and small circles as bell shapes (the
reader still says circle; the model says triangle). Neither judge is right about a shape that
is half one thing and half another; they are simply strict in different places. So the learned
judge is trustworthy on clean pictures and on the mistakes generators actually make (wrong
count, wrong colour), and not a substitute for the reader on borderline shapes.

### None fits: a floor, and what it costs (2026-11-23)

A closed-set judge picks the best caption it is offered, so five shapes come out "four". The fix
is a **cosine floor** (`pictures clip-calibrate clip-shapes`, written to
`checkpoints/clip-shapes/none_fits.json` with the step it belongs to): the 1st percentile of how
well clean val originals (the last 2,048 of each corpus, never the ones a report reads) match
their own canonical caption: 0.920 for shapes, 0.948 for scenes. A picture whose best caption
fits worse than that is judged **none fits**. It applies to canonical captions only; another
phrasing sits on its own scale.

The numbers that decided it (cosine with the asked caption):

| pictures | 1st pct | median |
|---|---|---|
| clean seen originals | 0.921 | 0.961 |
| G1 drawings the reader calls right | 0.80–0.92 | 0.96 |
| five or six shapes drawn for "four" (28) | 0.77 | **0.90** |
| clean originals of the **held-out** combinations | 0.88–0.90 | 0.96–0.97 |

So the floor catches most of the five-for-four pictures, and it also refuses the held-out
originals that fit a little less well because no training picture looked like them. The margin
(best caption's lead over the runner-up) was tried as well and separates them worse.

| | closed set | with the floor |
|---|---|---|
| G1 `imggen-shapes-gpu`, agree / kappa / model-only / reader-only | 95.4% / 0.90 / 19 / 3 | **96.7% / 0.93 / 6 / 10** |
| G1 `imggen-shapes64k-pos-long` | 97.7% / 0.88 / 11 / 0 | 97.5% / 0.88 / 2 / 10 |
| clean held-out originals, shapes / scenes | 100% / 100% | **92.2% / 77.3%** |
| clean seen originals | 100% | 99.0–99.2% (1% by construction) |

The floor turns a lenient judge into a strict one: its disagreements with the reader move from
"accepts what is wrong" to "refuses what is right", and on the pictures that matter most, the
never-seen combinations, it refuses up to a quarter. **A cutoff calibrated on what training
showed also refuses what is new**, which is exactly what a held-out test exists to accept. Both
verdicts are reported (`own_clip.closed` beside the floored one, and a "closed set" column in
`clip-report`), so a reader can see which kind of error a number carries. Offering the captions
that are missing (an open vocabulary, real for G4c's photos, where every val caption is a
candidate) is the better fix than any floor.

### Measured: drawing scenes (2026-11-23)

`ae-scenes` (24 min) is the scenes corpus's own autoencoder, because `ae-shapes` read scenes back
only 91% right; `ae-scenes` reads back **93%** (94% on the held-out combinations), so 93% is the
ceiling for anything drawn through it. `flow-text-scenes` (G4a's recipe on it, 18 min on the card)
then drew every one of the 270 facts 8 times, judged by the reader and by `clip-shapes`:

| report | seen, all right | held out, all right | circles on the right: shape | purple triangles |
|---|---|---|---|---|
| canonical, guidance 1 | 91.4% | 66.7% | 59.6% | 83.3% |
| `show_me` (never trained), g1 | 91.2% | 66.4% | 59.6% | 84.0% |
| `in_colour` (never trained), g1 | 91.2% | 64.6% | 65.0% | 69.4% |
| canonical, **guidance 3** | 91.1% | **84.9%** | **100%** | 85.4% |

* **Seen captions sit at the autoencoder's ceiling**: count and place are 92% each, size, colour
  and shape 99–100%. The 9% that is lost is mostly two shapes drawn touching, the same failure the
  autoencoder makes reading them back.
* **The new attribute generalises; the new combination needs guidance.** A circle has never been
  shown on the right, and at guidance 1 only 60% of those circles come out round (the rest are the
  squares and triangles training put there). Guidance 3 makes it 100%, and held out goes 66.7 →
  84.9% (paired 73–3, p 2e-18) while seen captions do not move (18–24, p 0.44). On the shapes,
  guidance stopped mattering once the data was enough; on scenes, where a held-out combination
  conflicts with a place, it still does.
* **Phrasings it never saw cost nothing measurable** (paired against canonical: `show_me` 11–12,
  p 1.0; `in_colour` 19–27, p 0.30), except that `in_colour` loses some purple (83% colour).
* **The two judges agree on seen pictures (98%, kappa 0.88) and part on held-out ones** (81%,
  kappa 0.63, and nearly every disagreement is the reader accepting a picture our model refuses):
  the floor at work, refusing what is new (see above).

## G4c: real photos (built 2026-11-23)

The first corpus nobody drew for us. COCO 2017: 118,287 training and 5,000 validation photos of
everyday scenes, each with five sentences written by people. `pictures coco` reads the three
downloaded archives member by member (never extracted), cuts each photo to its centre square
and resizes it to 64×64, and writes the same `images.bin` + manifest as every corpus here
(`kind: coco`, one fact per photo: its id and its five captions). 118k photos in two minutes;
1.4 GB.

```mermaid
flowchart LR
    C["a COCO caption"] --> T["the 300M small-code-py,<br/>frozen (it read web English)"]
    T --> F["flow model, 512 x 12,<br/>on an 8x8x16 latent"]
    F --> D["ae-coco's decoder"] --> P["64x64 photo"]
    P --> J["clip-coco: its own caption<br/>in the top 5 of 1,000?"]
    R["the real photo of<br/>that caption"] --> J
```

Three runs, each one of the earlier recipes pointed at photos:

| run | what | from |
|---|---|---|
| `ae-coco` | the continuous autoencoder, 8×8×**16** latent (a photo carries more than shapes on a flat ground), plain L1+L2: expect blur | G3b's `ae-shapes` |
| `clip-coco` | the contrastive judge: a 6-layer ViT and the frozen 300M; a photo's five captions are all its matches | G4b's `clip-shapes` |
| `flow-coco` | text to photo: the flow model, larger, on `ae-coco`'s latent, reading a random one of the photo's five captions through the frozen 300M | G4a's `flow-text-shapes` |

**The caption is read by the 300M, not `tiny`.** `tiny` only ever read children's stories;
"a giraffe standing next to a zebra" needs a model that has read the web. The text model runs on
the card (`text_device: auto`), and with 590,000 captions its vectors cannot all be cached
(`text_cache: 30000`); the rest are encoded every step, all the uncached captions of a batch in
one forward, padded **at the end**: a causal model's vector at a real token never sees what
follows, so a padded row equals the row alone (`tests/test_coco.py`, and
[lesson 35](lessons/35-padding.md) pads at the front).

**The report** (`pictures coco-report flow-coco --clip clip-coco`, `pictures/photos.py`): one
drawing for each of the first 1,000 val captions, and every number twice, for the drawings and
for the **real photos** of the same captions, with chance beside them: how well the drawing
matches its caption (and another photo's caption, the floor), whether its own caption is in the
top 1 / 5 / 10 of the 1,000, and the Fréchet distance between the drawings' and the real photos'
image vectors in our model's features, beside the same distance between two halves of the real
photos. It is FID's formula in our own features, so it is not FID. Two reports on the same
captions pair per caption (`pictures coco-compare`).

### Measured: real photos (2026-11-23)

All three runs by day on the card: `ae-coco` 33 min (40k steps, val **27.5 dB** PSNR: blurry, as
expected of plain L1+L2), `clip-coco` 50 min (15k steps; on its own val photos the right caption is
the closest in a batch 13.4% of the time, 37.8% in the top 5), `flow-coco` 4 h 40 min (60k steps,
0.26 s/step). `coco-report`, 1,000 val captions the flow model never saw, one drawing each:

| | match (cosine) | another photo's caption | own caption in top 1 / 5 / 10 of 1,000 |
|---|---|---|---|
| drawn, guidance 1 | 0.416 | 0.074 | 6.4 / 18.4 / 27.7% |
| drawn, guidance 3 | **0.578** | 0.037 | **26.1 / 59.7 / 76.1%** |
| the real photos | 0.489 | 0.059 | 11.5 / 33.5 / 46.8% |
| chance | | | 0.1 / 0.5 / 1.0% |

Distance to the real photos in our features: **0.08**, against **0.04** between two halves of the
real photos. Guidance 3 against 1, paired per caption on top 5: **436–23, p 5e-100**.

![Real COCO val photos above, flow-coco drawings of their captions below](img/coco-flow-g3.png)

*Real photo above, drawing below, guidance 3, the first 16 val captions.* The bear, the stop sign,
the bedroom, the kitchen, the baseball field, the skier and the surfer are recognisable at 64 px;
faces, bodies and lettering are smears ("STOP" comes out as "ƧMUP").

**Read the guidance-3 row with care: it beats the real photos, and that does not mean it is
better than real.** Guidance pushes each drawing toward what is most typical of its caption, which
is exactly what a contrastive judge rewards; a real photo is matched to one of its five captions
and also holds everything that caption leaves out. So past the real photos' ceiling the judge
measures how typical a drawing is, not how good. The two honest numbers are guidance 1 (well
above chance, below the ceiling) and the distance (twice the real photos' own). This is the
reason every number is printed beside the real photos': without that row, 59.7% would read as a
model that draws better than a camera. Two cautions not yet tested: the judge and the drawer read
the caption through the same frozen 300M, so their errors may agree; and the ceiling is the real
photos as photographed, not through `ae-coco`, whose blur the drawings inherit.

## Sharper photos (built 2026-11-23)

The photos above are blurry, and the first question is where the blur comes from. A drawing is
painted by `ae-coco`'s decoder, so it can be no sharper than that decoder. `pictures ae-report`
passes the 1,000 val photos through an autoencoder and judges what comes back with the same
contrastive model, so the autoencoder gets the same table as a drawing:

| `ae-coco`, 1,000 val photos | match | top 1 / 5 / 10 | sharpness | PSNR |
|---|---|---|---|---|
| the real photos | 0.489 | 11.5 / 33.5 / 46.8% | 1.00 | |
| through `ae-coco` | 0.455 | 9.3 / **25.0** / 37.1% | **0.54** | 27.75 dB |

**Sharpness** (`measure.sharpness`) is the power above a quarter of a cycle per pixel (fine
texture and sharp edges; Nyquist is half a cycle), against the real photos': 1.00 is as sharp,
below 1 is blurrier. `ae-coco` keeps 54% of it, 38% of the finest band. And the autoencoder alone
costs eight points of top 5 (33.5 → 25.0%). So the honest ceiling for a drawing through `ae-coco`
is 25%, not the real photos' 34%, and `coco-report` now prints that row too ("real photos through
its autoencoder").

**Why L1 + L2 blurs.** When the decoder cannot tell exactly where an edge or a blade of grass
falls, the average of the places it might be costs least, and an average of edges is a smear.
To a pixel loss a sharp edge one pixel off is wrong twice, once where it is and once where it
should have been. Nothing in the loss prefers it.

**The fix: a patch discriminator** (`pictures/adversarial.py`). A second, small network looks at
38-pixel patches of a photo and says whether each came from a real photo or from the decoder; the
decoder is also trained to make its patches score as real. A smear does not: real photos have
texture. This is how Stable Diffusion's autoencoder is trained (it also uses a pretrained
perceptual network, which this repo does not have, since everything here is trained by us).

```mermaid
flowchart LR
    X["photo"] --> E["encoder"] --> Z["latent 8x8x16"] --> D["decoder"] --> R["reconstruction"]
    R --> L["L1 + L2 + KL<br/>(as before)"]
    R --> P["patch discriminator:<br/>8x8 real/fake scores"]
    X --> P
    P --> G["decoder: make R's<br/>patches read as real"]
    P --> H["discriminator: tell<br/>X from R (hinge)"]
```

Four details, each pinned by a test (`tests/test_sharper.py`):

* **Hinge losses.** The discriminator pushes real scores above +1 and fake ones below −1 and then
  stops, so it cannot run away from a decoder still learning. The decoder's loss is *minus* the
  score of its own patches; drop the minus and it learns to look more fake while every curve
  still moves ([lesson 36](lessons/36-adversary.md)).
* **An adaptive weight.** The adversarial gradient at the decoder's last layer is scaled to the
  size of the reconstruction gradient there, times `weight` (0.5). A fixed weight is either too
  weak early or, once the discriminator is confident, strong enough to paint texture that is not
  in the photo.
* **A late start.** The discriminator switches on at step 10,000 of 40,000, once the autoencoder
  already reconstructs (`ae-coco` was at 26.3 dB by then).
* **Best is the latest checkpoint** once the adversary has started. The pixel loss rises as the
  decoder trades averages for texture, so any rule that ranks by it picks the least sharp
  checkpoint there is. The first version ranked by it "from the start on", picked step 10,000,
  one step in, and measured sharpness 0.47 for a run whose last step reached 0.77.

**The experiment** is two controlled pairs, each one change apart (a test asserts it):
`ae-coco` → `ae-coco-gan` (the `adversarial:` section), and `flow-coco` → `flow-coco-gan` (the
latent it draws in). The question is whether the detail the adversary adds survives being
*drawn* rather than reconstructed: a flow model learns the latent's distribution, and fine texture
is the part of it least determined by the caption.

```bash
python -m aksharallm.pictures ae-report ae-coco                      # the blurry one, measured
scripts/audio.sh ae-coco-gan                                         # + the discriminator
python -m aksharallm.pictures ae-report ae-coco-gan --against ae-coco   # paired per photo
scripts/audio.sh flow-coco-gan                                       # flow on its latent
python -m aksharallm.pictures coco-report flow-coco-gan --clip clip-coco --guidance 3
python -m aksharallm.pictures coco-compare A.json B.json             # same captions, paired
```

### Measured: the reconstructions (2026-11-23)

`ae-coco-gan` trained 40,000 steps in 39 minutes on the card (by day, the user's go-ahead). The
discriminator stayed contested throughout: right about 50–75% of the time on real patches and
55–95% on reconstructed ones, never pinned near 100% (it has won) or 50% (it learns nothing).
`ae-report`, 1,000 val photos, paired photo by photo against `ae-coco`:

| | sharpness | top 5 | distance to real | PSNR |
|---|---|---|---|---|
| the real photos | 1.00 | 33.5% | 0.041 (two halves) | |
| `ae-coco` | 0.54 | 25.0% | 0.054 | 27.75 dB |
| `ae-coco-gan` | **0.77** | 25.6% | **0.022** | 26.06 dB |

Closer to the real photo's fine detail on **992 of 1,000** photos (p 5e-282), and the price is
PSNR on every photo (1,000 of 1,000, −1.7 dB): the decoder now puts texture where the photo has
texture, not always in exactly the same pixels, and a pixel metric counts that as error twice.
The judge's top 5 did not fall, which is the check that the texture is the photo's and not
invented. The distance to the real photos fell **below** that between two halves of the real
photos: in our judge's features a set of these reconstructions is as close to the real set as
the real set is to itself.

![Real photos (top), through ae-coco (middle), through ae-coco-gan (bottom)](img/ae-coco-gan.png)

*Top: real val photos. Middle: through `ae-coco`. Bottom: through `ae-coco-gan`.* The bookcase,
the bear's fur, the grass and the letters on the stop sign come back; faces at this size do not.

### Measured: the drawings (2026-11-24)

`flow-coco-gan` is `flow-coco` with one change, the latent it draws in. It trained 60,000 steps
over the evening and the night window (val 1.241 against `flow-coco`'s 1.270). `coco-report` on
the same 1,000 val captions and the same seeds, now with the real photos through each model's
own autoencoder as the row a drawing is read against:

| | sharpness | top 5, g1 | top 5, g3 | distance, g1 / g3 |
|---|---|---|---|---|
| real photos | 1.00 | 33.5% | 33.5% | 0.041 (two halves) |
| real through `ae-coco` | 0.54 | 25.0% | | 0.054 |
| real through `ae-coco-gan` | 0.77 | 25.6% | | 0.022 |
| `flow-coco` drawings | 0.47 / 0.51 | 18.4% | 59.7% | 0.084 / 0.077 |
| `flow-coco-gan` drawings | **0.68 / 0.71** | **22.1%** | 61.3% | **0.047 / 0.063** |

* **The texture survives being drawn.** The drawings keep 68–71% of the real photos' fine detail
  against 47–51% before, close to what their autoencoder can reproduce at all (77%). The worry
  was that fine texture is the part of a picture a caption says least about, so a flow model
  might average it away again; it mostly does not.
* **And the drawings got more right, not only sharper.** At guidance 1, the honest number, top 5
  goes 18.4 → 22.1% (paired per caption **101–64, p 0.005**): 86% of what the autoencoder alone
  allows (25.6%). At guidance 3, 59.7 → 61.3% (111–95, p 0.30, no difference), where the judge
  is past the real photos and rewards typical pictures anyway.
* **The distance to the real photos nearly halves at guidance 1** (0.084 → 0.047), most of the
  way to the 0.041 between two halves of the real photos. Guidance 3 moves the set away from real
  photos again (0.063), as it should: it trades variety for typical pictures.

![Real photos (top), flow-coco (middle), flow-coco-gan (bottom), same captions and seeds, guidance 3](img/flow-coco-gan.png)

*Top: real val photos. Middle: `flow-coco`. Bottom: `flow-coco-gan`. Same captions, same noise,
guidance 3.* The layouts match because the seeds do; the bear's fur, the grass, the kitchen
counters and the crowd behind the batter are textured rather than painted flat. Faces and
lettering are still wrong ("STOP" reads as a mirrored scrawl): at 64 px with this judge that is
the next problem, and it is the caption's and the flow model's, no longer the autoencoder's.

## Larger photos (built 2026-11-24)

A face in a 64-px photo is a handful of pixels, and the letters on a sign are one or two each.
No model can draw what the picture has no room for. So the next step is the same recipe at
**128×128**: four times the pixels, and in the latent four times the cells, so a face or a word
gets cells of its own rather than sharing one with its surroundings.

Two runs, each the 64-px one scaled rather than changed:

| run | at 64 px | at 128 px |
|---|---|---|
| autoencoder (with the discriminator) | `ae-coco-gan`: 8×8×16 latent | `ae-coco128-gan`: **16×16×16** |
| numbers a photo / pixels a photo | 1,024 / 12,288 (12×) | 4,096 / 49,152 (**12×**, the same) |
| flow model | `flow-coco-gan`: 64 tokens of 16 | `flow-coco128-gan`: 2×2 patches, **64 tokens of 64** |
| transformer, text model, steps | 512×12, frozen 300M, 60k | the same |

The compression is kept equal on purpose (a test asserts it): squeezing 128-px photos into the
64-px run's 1,024 numbers would make "is 128 better" a question about the latent, not the
picture. And the flow model reads the same 64 tokens with the same transformer, so a step costs
about the same and the comparison is about what is drawn, not how big the drawer is. The
autoencoder costs more: four times the pixels a picture, so batch 32 for 60,000 steps.

**Judging a 128-px drawing with a 64-px judge.** `clip-coco` was trained at 64 px. Every
picture is shrunk to 64 before it is judged (`measure.shrink`, the same area filter the 64-px
corpus was packed with; a test checks that a photo packed large and shrunk is the photo packed
small). So the judge scores both models on the same pictures it can see, and any gain in top 5
is a gain in what was drawn, not in how much detail the judge is shown. Sharpness is reported
twice: at the drawing's own size against the real photos at that size, and **at 64 px**
(`sharpness_judged`), the one that compares the two models on one scale. Reports read the val
photos of the size the model trained on (`coco128-val`) unless told otherwise.

What to expect, written before the run: the judge cannot see faces at 64 px either, so top 5 may
move little; the case for 128 px is in the gallery (faces, text) and in sharpness at 64 px
(detail that survives shrinking). If the drawings at 128 are no better *at 64*, the honest
reading is that this model has no more to say about a caption at 128 than at 64.

```bash
python -m aksharallm.pictures coco --out data/vision/coco128 --size 128   # the three zips first
scripts/audio.sh ae-coco128-gan
python -m aksharallm.pictures ae-report ae-coco128-gan                    # reads coco128-val
scripts/audio.sh flow-coco128-gan
python -m aksharallm.pictures coco-report flow-coco128-gan --guidance 1
python -m aksharallm.pictures coco-compare A.json B.json                  # vs flow-coco-gan's
```

### Measured: 128 px against 64 px (2026-11-24/25)

The autoencoder trained 60,000 steps in 1 h 51 min, and the flow model 60,000 steps over two
daytime sessions (a pause at step 18,355; 0.27–0.30 s/step, 11 GB). The same 1,000 val captions
and seeds as `flow-coco-gan`, judged by `clip-coco` at 64 px:

| | 64 px (`ae-coco-gan` / `flow-coco-gan`) | 128 px (`ae-coco128-gan` / `flow-coco128-gan`) |
|---|---|---|
| autoencoder PSNR | 26.1 dB | **27.7 dB** |
| real photos through the autoencoder: top 5 (real photos 33%) | 25.6% | **31.1%** |
| real photos through the autoencoder: distance to the real photos | 0.022 | **0.004** |
| drawings, sharpness at 64 px, g1 / g3 | 0.68 / 0.71 | **0.75 / 0.78** |
| drawings, distance to the real photos, g1 / g3 (two halves of the real: 0.041) | 0.047 / 0.063 | **0.035** / 0.060 |
| drawings, top 5 at g1 | **22.1%** | 18.1% (171 captions to 131, p 0.025) |
| drawings, top 5 at g3 | **61.3%** | 55.4% (201 captions to 142, p 0.002) |

![Real photos (top) and flow-coco128-gan drawings (bottom), guidance 3](img/flow-coco128-gan.png)

**The bigger latent works and the drawings do not use it.** The autoencoder at 128 px loses
almost nothing the judge reads (top 5 31% against the real photos' 33%, where the 64-px one
stopped at 26%), so the ceiling on a drawing went up by five points. The drawings went the other
way: sharper, closer to the real photos as a population, and *worse* at matching their own
caption, on both guidance settings and significantly. Bears, stop signs, skiers, kitchens and
tennis courts are recognisable; faces and lettering are no better than at 64 px.

The likely reason is the one thing the design held fixed. The same 512×12 transformer reads the
same 64 tokens, but each token is now a 2×2 patch of a 16×16 latent: 64 numbers rather than 16,
for a picture with four times the pixels, in the same 60,000 steps. Texture is local and comes
out well; *what goes where* is the part the caption decides, and that got harder at the same
compute. Holding the model fixed answered the question it was meant to answer ("does a bigger
picture help this drawer?", no) and points at the next one: 256 tokens (patch 1) or a bigger
transformer at 128 px, which is a compute question, not a recipe one.

## G5: moving pictures (2026-11-25)

Everything above draws one still picture. A video is several pictures that have to agree with
each other: "two red circles moving left" is two red circles in **every** frame, the **same**
two, a few pixels further left each time. Those three demands (each frame right, the frames
consistent, the change between them the asked one) are what text-to-video adds to
text-to-image, and on synthetic shapes every one of them can be checked exactly.

**The corpus** (`pictures/video.py`, `pictures videos`) is 48,000 clips of 8 frames at 64×64:
1–3 shapes, 5 colours, 3 shapes, and a motion (left, right, up or down, 3 pixels a frame, 21
pixels over the clip). The shapes move together, start where the whole path stays inside the
frame, and never touch. A clip is stored as its description and a seed and rendered again
whenever its pixels are needed: 4.7 GB of pixels would describe what `render_clip` makes in a
millisecond. 180 facts in all; two combinations never appear in training:

* **purple triangles**, the held-out combination of every still step, now moving;
* **circles moving up**: circles move every other way in training, and squares and triangles
  move up, so the model has to put a shape and a motion together that it has never seen
  together. This is the new question.

**The judge** is the still-picture reader on every frame, plus one rule for motion: the centre
of all the shapes' pixels, first frame against last, has to move the right way by at least half
the 21 pixels (`MIN_TRAVEL`). A clip says its caption only if all eight frames read the right
count, colour and shape *and* the motion is right, so a clip that flickers, drops a shape for
one frame or stands still fails, however good its best frame is. **Steady** is the share of
frames that read right, which shows that kind of failure before it shows in "all". The positive
control: the reader is right on every original (3,600 checked in the tests, 500 before each
run), and on the same clips passed through `ae-shapes` and back, so 100% is reachable for a
drawing in its latent.

**The model is G4a's, drawing eight frames at once.** Each frame becomes `ae-shapes`'s 8×8×8
latent (every frame encoded on its own, normalised per channel over the training clips), so a
clip is 8 × 64 = **512 tokens**, all in one bidirectional sequence with the time token and the
caption read by frozen `tiny`. Attention runs across space and time together, which is how Sora
and Veo's space-time transformers work. One parameter is new: a **frame embedding** added to
every patch of a frame, beside the row and column embeddings. RoPE already gives every token a
place in the flattened sequence, but the frame embedding says which frame outright. The decoder
paints each frame separately. `FlowConfig.frames` (default 1) is the only switch, and a still
model builds no frame embedding, so every earlier checkpoint loads unchanged.

```mermaid
flowchart LR
    C["caption: two red circles<br/>moving left"] --> T["frozen tiny:<br/>12 vectors"]
    N["noise: 8 frames<br/>x 8x8x8"] --> P["512 tokens<br/>+ row, column, frame"]
    T --> F["flow transformer,<br/>bidirectional over<br/>space and time"]
    P --> F
    F -->|"50 Euler steps"| L["8 latents"]
    L --> D["ae-shapes decoder,<br/>frame by frame"]
    D --> J["reader on every frame<br/>+ the centre's motion"]
```

```bash
python -m aksharallm.pictures videos                       # data/vision/videos48k (seconds)
python -m aksharallm.pictures video-read                   # the judge on originals: 100%
python -m aksharallm.pictures video-read --through ae-shapes   # the ceiling for drawings
python -m aksharallm.pictures video-latents ae-shapes      # 393 MB; ~1 min on the card
scripts/audio.sh flow-video-shapes                         # 30,000 steps, ~75 min
python -m aksharallm.pictures video-report flow-video-shapes --guidance 1 --k 8
python -m aksharallm.pictures video-draw flow-video-shapes "three purple triangles moving up"
python -m aksharallm.pictures video-compare A.json B.json  # paired clip by clip
```

In the portal: Pictures → **Moving pictures (G5)**: reports with their looping GIFs, Draw from a
sentence, a paired comparison, and the jobs.

### Measured: the first run (2026-11-25)

30,000 steps in 81 minutes on the card (0.15 s/step, 512 tokens; the still G4a model took 16
minutes for 64), val 0.0704. Reports at k = 8: every one of the 180 captions drawn 8 times
(same seeds in every report, so they pair), every frame read back:

| | clips | count | colour | shape | motion | **all** | steady |
|---|---|---|---|---|---|---|---|
| seen captions, guidance 1 | 1,224 | 87.3% | 99.8% | 98.3% | 99.8% | **86.2%** | 87.3% |
| held out: purple triangles | 96 | 89.6% | 100% | 96.9% | 100% | **86.5%** | 89.5% |
| held out: **circles moving up** | 120 | 86.7% | 98.3% | 98.3% | 98.3% | **86.7%** | 87.4% |
| seen, guidance 3 | 1,224 | 82.8% | 100% | 98.4% | 100% | 81.7% (86–141, p 3e-4) | 82.8% |
| seen, "… going up" (never trained) | 1,224 | 84.2% | 98.9% | 97.4% | 98.8% | 82.8% (49–91, p 5e-4) | 84.1% |
| circles moving up, "going" | 120 | | | | | 86.7% (4–4, p 1) | |

![Every held-out caption, one clip each, frames left to right: purple triangles moving left, right, down, up; circles moving up](img/video-g5-held.png)

(The same clips loop in [`img/video-g5-held.gif`](img/video-g5-held.gif); one clip per seen
caption in [`img/video-g5-seen.gif`](img/video-g5-seen.gif).)

What it says:

* **Motion is solved, and it composes.** The shapes move the asked way in 98–100% of clips,
  including circles moving up, which no training clip ever showed: circles moving up are drawn as
  well as anything it was trained on (86.7% against 86.2%). Colour and shape hold in every frame
  (97–100%). The new question G5 asked has a clean answer.
* **Count is what is left, and it is not flicker.** Every miss is a wrong number of shapes, and
  a failing clip is wrong in nearly every frame: 87.3% of frames read right against 86.2% of whole
  clips, so a failed clip has on average one frame in twelve right. In the gallery it is an extra
  circle drawn in the first frame and carried, moving with the others, to the last. The clip is
  consistent with itself and wrong about the caption. By count: one shape 94.6%, two 85.4%,
  three 78.8%. The still model (G4a) counts 99% right, so drawing eight frames at once has cost
  counting most of all, with the same model size and the same 30,000 steps spread over eight
  times the tokens.
* **Guidance 3 hurts** (81.7%, p 3e-4), as it did for the still models once they drew well:
  it pushes count further off. **A phrasing never trained on** costs 3 points on seen captions
  (p 5e-4) and nothing on circles moving up.

The judge is exact on all of this: the originals read 100%, and so do the originals through
`ae-shapes`, so none of the 14% is the decoder's or the reader's.

### Measured: a bigger model for counting (2026-11-26)

`flow-video-shapes-big` is the same config with a wider and deeper transformer (512 wide, 12
layers, 8 heads: 39.3M parameters against 14.6M), and nothing else;
`test_the_bigger_video_model_changes_only_the_transformers_size` pins that. Same corpus, latents,
30,000 steps and seed. It took 169 minutes on the card (0.37 s/step) against 81, val 0.0510
against 0.0704. Same 180 captions × 8 clips and seeds as the first run, so every clip pairs:

| | first run (14.6M) | bigger (39.3M) | bigger only right / first only right | p |
|---|---|---|---|---|
| seen captions | 86.2% | **94.7%** | 142 / 38 | 3e-15 |
| held out: purple triangles | 86.5% | **95.8%** | 10 / 1 | 0.01 |
| held out: circles moving up | 86.7% | **97.5%** | 15 / 2 | 0.002 |
| one shape | 94.6% | 97.7% | | |
| two shapes | 85.4% | 95.6% | | |
| three shapes | 78.8% | **91.7%** | | |

![Every held-out caption from the bigger model, one clip each](img/video-g5-big-held.png)

* **Count was the model's size.** Seen count goes 87.3% → 94.8%, and most of the gain is where
  the error was: three shapes +12.9 points, two +10.2, one +3.1. Colour, shape and motion stay at
  99.7–100%.
* **The held-out combinations gain as much as the seen ones**, so the extra capacity went into
  drawing, not into memorising the training facts: circles moving up 97.5%, above the seen
  captions.
* **The matched-compute control says it is size, not compute.** The bigger model spent 2.1 times
  the GPU time, so `flow-video-shapes-long` gives the first model that time as steps: 63,000
  instead of 30,000, nothing else changed (`test_the_matched_compute_control_changes_only_the_
  number_of_steps`), 10,166 s against 10,146, val 0.0553. Same captions, clips and seeds:

| | first run, 30k steps | **same model, 63k steps** | bigger, 30k steps |
|---|---|---|---|
| seen captions | 86.2% | 90.8% | **94.7%** |
| held out: purple triangles | 86.5% | 90.6% | **95.8%** |
| held out: circles moving up | 86.7% | 80.8% | **97.5%** |
| one / two / three shapes | 94.6 / 85.4 / 78.8% | 96.7 / 89.2 / 84.2% | 97.7 / 95.6 / 91.7% |

  Bigger against longer, paired: seen 90–43 (p 6e-5), circles moving up 22–2 (p 4e-5), purple
  triangles 6–1 (p 0.13). Longer against the first run: seen 120–63 (p 3e-5), circles moving up
  8–15 (p 0.21, not significant). **More steps buy about half of the gain on seen captions and
  none on the combination it never saw**: the longer model draws seen counts better and is, if
  anything, worse at circles moving up, where a third of its misses also lose the motion or the
  shape (95% each against 100% for the bigger model). The same GPU hours spent on width and depth
  win every row. This is the opposite of the distillation result (docs/24), where steps beat
  soft targets: there the model was already big enough for its data; here, drawing eight frames
  at once needs more model than G4a's still pictures, which count 99% at the small size.

## G5b: bouncing shapes (2026-11-27)

G5's clips were fully described by their caption: "two red circles moving left" says where
every shape goes. A **bounce** is not in a sentence. Where a shape is in frame five depends on
where it started, how fast it was going and which walls it met, so G5b asks what a world model
asks ([doc 25](25-world-model.md) asks it on a grid): **given the first two frames, draw the
next six.** Frame one says where every shape is, frame two how fast and which way each is going,
and the rest is physics the simulator wrote (`pictures/bounce.py`):

* every shape has **its own velocity**, each component 2.5–5.5 pixels a frame, either sign;
* it moves in a straight line and **reflects off the four walls** like a ball off a cushion;
* two shapes never meet (a start whose paths would bring them within two radii is redrawn), so
  the only physics is walls;
* no shape bounces **between the two given frames**, or the displacement they show would lie
  about its velocity. A first version allowed it, and the `straight on` baseline then got only 75%
  of the clips that do not bounce later, because the two frames did not say what they seemed to.

91% of clips bounce at least once in the six frames to be predicted. Held out of training:
purple triangles, and **circles bouncing off the top wall** (circles bounce off the other three,
squares and triangles off the top).

```mermaid
flowchart LR
    S["start + velocities<br/>(seeded)"] --> P["trajectory: straight lines,<br/>reflected at the walls"]
    P --> R["render 8 frames"]
    R --> C["frames 1-2<br/>given, clean"]
    C --> M["flow model draws<br/>frames 3-8"]
    M --> J["reader + every shape<br/>within 2 px of the physics"]
    P --> J
```

**The model** is the 39M G5 model, the size that counted, with one key: `flow.context_frames:
2`. The given frames enter the sequence clean (the real latent, not noise), carry a "given"
embedding beside the frame embedding, are held fixed through every Euler step while drawing,
and carry **no loss**, so all of the training signal is prediction.

**The judge knows the answer.** For each predicted frame the still reader must read the right
count, colour and shape, and every drawn shape's centre must be within **2 pixels** of the true
clip's (best of every pairing of drawn to true shapes). A clip is right only if all six frames
are. The test set is fixed (`test_set`: 900 clips training could have shown, 120 of each held-out
group, seeds far from the corpus's), so every report pairs clip by clip. Positive control: the
true clips score 100%, and so do the true clips through `ae-shapes` (worst centre error 0.31 px).

**Two baselines say what a number means**, computed from the physics on the same clips:

| baseline | seen | seen, bouncing | seen, not bouncing | circles off the top |
|---|---|---|---|---|
| **straight on**: the velocity of frames 1–2, never reflected | 9.8% | 1.1% | 100% | 0% |
| **frozen**: frame 2 repeated | 0% | 0% | 0% | 0% |

A model that has learned to slide shapes along scores about `straight on`; one that has learned
the bounce beats it on exactly the 91% of clips where something bounces.

```bash
python -m aksharallm.pictures bounces                                   # data/vision/bounce48k (~5 min)
python -m aksharallm.pictures bounce-read --through ae-shapes           # judge, baselines, ceiling
python -m aksharallm.pictures video-latents ae-shapes --corpus data/vision/bounce48k --device cuda
scripts/audio.sh flow-bounce-shapes                                     # 30k steps, ~2.7 h
python -m aksharallm.pictures bounce-report flow-bounce-shapes          # 1,140 clips, paired
python -m aksharallm.pictures bounce-compare A.json B.json
```

In the portal: Pictures → **Bouncing shapes (G5b)**: reports with the true-above-drawn gallery,
the baselines beside each row, paired compare, and the corpus, judge and report jobs.

### Measured: the bounce is learned, the speed is not read exactly

`flow-bounce-shapes`: 39M, 30,000 steps in 2 h 40 min (0.32 s/step), val 0.0692. All 1,140 test
clips, the first 2 frames given, guidance 1:

| clips | n | looks right | **all** (within 2 px) | within 1 / 3 / 4 px | straight on | frozen |
|---|---|---|---|---|---|---|
| seen | 900 | 99.6% | **20.0%** | 3.3 / 47.0 / 71.7% | 9.8% | 0% |
| · bouncing | 821 | 99.5% | 18.0% | 2.4 / 44.3 / 69.9% | 1.1% | 0% |
| · not bouncing | 79 | 100% | 40.5% | 12.7 / 74.7 / 89.9% | **100%** | 0% |
| held out: purple triangles | 120 | 98.3% | 13.3% | 0.8 / 34.2 / 59.2% | 10.0% | 0% |
| held out: circles off the top | 120 | 99.2% | 17.5% | 2.5 / 47.5 / 72.5% | 0% | 0% |

Median distance from the physics, predicted frames 3 → 8:

```
seen, bouncing      0.8  1.1  1.6  2.1  2.5  3.1 px
seen, not bouncing  0.5  0.8  1.1  1.5  1.8  2.1 px
straight on (bouncing, measured at step 10k for scale)   2.3  4.6  11.3  20.1  27.6  35.9 px
```

Three readings, each from the numbers rather than the headline:

1. **The bounce is learned.** A clip that bounces drifts about as fast as one that does not
   (3.1 vs 2.1 px by frame 8), where ignoring the wall puts a shape 36 px away. Circles bouncing
   off the top wall, which no training clip showed, drift exactly as the seen clips do (3.0 px).
   At step 10,000 the bouncing clips were at 9.4 px by frame 8: the bounce came late in training.
2. **What fails the 2 px bar is the speed.** The error grows by ~0.45 px every frame, the same
   with and without a bounce: the velocity is read from the two given frames slightly wrong and
   the mistake compounds. On the 79 clips that do not bounce, sliding straight on (exact by
   construction) beats the model 100% to 40.5%. The latent is not the limit: the true clips
   through `ae-shapes` are within 0.31 px.
3. **Purple triangles are the weak group** (13.3%, 3.6 px), not the never-seen wall: the
   combination is new to the picture side, the wall is just physics.

![flow-bounce-shapes: true clip above, drawn below; frames 1-2 given](img/flow-bounce-shapes.png)

What would close the gap: more given frames (three frames give two velocity readings, tried
next), more steps (the bounce arrived after step 10k and the val loss was still falling), or a
model that reads the given frames at a finer grain than 8-pixel latent cells.

### Three given frames

`configs/flow-bounce-shapes3.yaml` is `flow-bounce-shapes` with one key changed,
`context_frames: 3` (a test pins it). Same corpus, latents, test clips and seed. To pair the two,
they must be judged on the **same frames**: the three-frame model draws frames 4-8, so the
two-frame model is re-judged from frame 4 (`bounce-report --judge-from 4`, file `...-from4.json`),
and `bounce-compare` refuses two reports judged from different frames. Each baseline reads the
frames its model was given: straight on keeps the velocity of the *last two* given frames.

```mermaid
flowchart LR
    A["two given<br/>frames 1-2"] --> D["draws 3-8"] --> J["judged 4-8<br/>(--judge-from 4)"]
    B["three given<br/>frames 1-3"] --> E["draws 4-8"] --> K["judged 4-8"]
    J --> C["bounce-compare<br/>paired, clip by clip"]
    K --> C
```

The two-frame model judged from frame 4: seen **20.0%** (unchanged: its error only grows, so a
clip's worst frame is the last), within 4 px 71.7%, median error 1.1 → 3.0 px over frames 4-8.

```bash
python -m aksharallm.pictures bounce-report flow-bounce-shapes --judge-from 4
scripts/audio.sh flow-bounce-shapes3
python -m aksharallm.pictures bounce-report flow-bounce-shapes3
python -m aksharallm.pictures bounce-compare logs/pictures/bounce-flow-bounce-shapes-step29999-g1-from4.json \
    logs/pictures/bounce-flow-bounce-shapes3-step29999-g1.json
```

**Measured (2026-11-28):** `flow-bounce-shapes3`, 30k steps in 2 h 40 min (val 0.0678 against
0.0692), the same 1,140 clips judged on frames 4-8 at guidance 1, paired clip by clip:

| clips | two given | three given | three only / two only | p |
|---|---|---|---|---|
| seen (900) | 20.0% | **74.2%** | 498 / 10 | 7e-133 |
| · bouncing in frames 4-8 (785) | 17.6% | **71.3%** | 432 / 10 | 1e-113 |
| · not bouncing (115) | | **93.9%** (straight on 68.7%) | | |
| held out: purple triangles | 13.3% | **70.8%** | 70 / 1 | 6e-20 |
| held out: circles off the top | 17.5% | **82.5%** | 80 / 2 | 1e-21 |

Within 1/2/3/4 px, seen: 3.3/20.0/47.0/71.7% → **20.4/74.2/96.7/98.9%**. Shapes look right
99.9%.

**It is the speed, not the shorter horizon.** The three-frame model predicts one frame fewer, so
compare the error by *frames ahead of the last given frame* (seen, median px):

| frames ahead | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| two given | 0.71 | 1.12 | 1.58 | 2.06 | 2.51 | 3.04 |
| three given | 0.52 | 0.74 | 1.00 | 1.12 | 1.41 | |

The two-frame error grows by ~0.46 px a frame, the three-frame error by ~0.22: a second velocity
reading halves the speed error, which is what a misread speed predicts and a missed bounce would
not. It now beats sliding straight on even on the clips that never bounce (93.9% vs 68.7%), where
straight on is the exact physics until the drawn shapes drift. The held-out combinations gain as
much as the seen ones. What is left is ~0.3 px of drift per frame: 20% of clips stay within
**1 px** in every frame.

![true clips above, drawn below, three given frames](img/flow-bounce-shapes3.png)

A pairing bug found reading it: `bounce-compare` split the "bouncing" row by each item's stored
flag, which is for the corpus's own frames 3-8, so judged from frame 4 it counted 821 clips where
the report counted 785. It now recomputes the bounce for the frames judged (`bounces_from`), and
its refusal names the 1-based frame `--judge-from` takes. Both pinned by tests, both mutants red.

### Four given frames

The three-frame model still drifts ~0.2 px a frame. Is that a speed it could read better with one
more frame, or the floor of the latent (0.31 px worst through the shapes autoencoder)?
`configs/flow-bounce-shapes4.yaml` is `flow-bounce-shapes3` with `context_frames: 4` and nothing
else (a test pins it). It draws frames 5-8, so all three models are judged from frame 5 and paired
clip by clip:

```bash
scripts/audio.sh flow-bounce-shapes4
python -m aksharallm.pictures bounce-report flow-bounce-shapes4
python -m aksharallm.pictures bounce-report flow-bounce-shapes3 --judge-from 5
python -m aksharallm.pictures bounce-report flow-bounce-shapes --judge-from 5
python -m aksharallm.pictures bounce-compare logs/pictures/bounce-flow-bounce-shapes3-step29999-g1-from5.json \
    logs/pictures/bounce-flow-bounce-shapes4-step29999-g1.json
```

The thing to read is the error per frame ahead of the last given frame: if it grows ~0.1 px a frame
the extra reading helped again; if it stays at ~0.2, the remaining drift is not the speed reading.

**Measured (2026-12-01, night window):** `flow-bounce-shapes4`, 30k steps in 2 h 57 min (0.34
s/step), best val 0.0697 at step 28,000 (that checkpoint is the one scored). The same 1,140 clips,
all three models judged on frames 5-8, paired clip by clip against the four-frame model:

| clips | two given | three given | four given | four only / three only | p (vs three) |
|---|---|---|---|---|---|
| seen (900) | 20.0% | 74.2% | **97.4%** | 220 / 11 | 1e-51 |
| · bouncing in frames 5-8 (719) | 16.8% | 71.6% | **97.4%** | 195 / 10 | 1e-45 |
| · not bouncing (181) | 32.6% | 84.5% | **97.8%** (straight on 66.9%) | | |
| held out: purple triangles | 13.3% | 70.8% | **96.7%** | 33 / 2 | 4e-8 |
| held out: circles off the top | 17.5% | 82.5% | **99.2%** | 21 / 1 | 1e-5 |

Against the two-frame model it is 697 / 0 on seen clips. Within 1/2/3/4 px, seen:
**51.2 / 97.4 / 99.6 / 99.6%**; shapes look right 100%.

**But that table mixes horizons**: judged from frame 5, the four-frame model predicts 1-4 frames
ahead and the three-frame one 2-5. Scoring each model on *its own first four predicted frames*
(redrawn with the same seed, judged with the frame count cut to given + 4; the four-frame row
reproduces 97.4% exactly) separates the two effects:

| first 4 predicted frames, seen | 1 ahead | 2 | 3 | 4 | all within 2 px | within 1 px |
|---|---|---|---|---|---|---|
| two given | 0.71 | 1.12 | 1.58 | 2.06 | 45.8% | 10.0% |
| three given | 0.52 | 0.74 | 1.00 | 1.12 | 87.8% | 29.8% |
| four given | 0.50 | 0.57 | 0.71 | 1.00 | **97.4%** | **51.2%** |

(median px from the physics; the medians sit on the grid of distances between whole-pixel
centres, 0.5 / 0.71 / 1.0 / 1.12 / 1.41, so read the slope to about ±0.05.) At the same horizon,
the fourth frame still takes seen clips from 87.8% to 97.4% within 2 px and from 30% to 51% within
1 px. The **growth per frame did not halve again**: ~0.45 → ~0.20 → **~0.17 px a frame**. So the
answer to the question above is mostly "no": a second velocity reading fixed most of the speed
error, and a third trims what is left without changing its rate. Roughly 0.17 px a frame is now
close to what the shapes autoencoder itself loses (0.31 px worst, 0 median on the true clips), so
further gains would come from a finer latent or a longer clip, not from more given frames.
The held-out combinations gain as much as the seen ones again: circles off the top wall, never in
training, are 99.2%.

![true clips above, drawn below, four given frames](img/flow-bounce-shapes4.png)

Bookkeeping: the night queue's compare step asked for `-step29999-` while the report is named
after the checkpoint it scored (`ckpt_best`, step 28,000), so it failed and both compares were run
by hand the next morning. A queue should glob the report it just wrote rather than predict its
name.

## G5c: collisions (2026-12-01)

G5b's shapes met only walls; the corpus redrew any start whose shapes would come near each other.
G5c lets them meet. Two shapes that touch now bounce off each other **elastically, like equal
billiard balls**: at contact each keeps the part of its velocity across the line between their
centres and the two swap the part along it, so momentum and energy are both kept. Physics no
longer belongs to one shape at a time, and a clip's future depends on where *every* shape is.

```mermaid
flowchart LR
    G["frames 1-3 given<br/>(clean: no wall,<br/>no collision)"] --> M["flow model draws<br/>frames 4-8"]
    S["simulator: walls<br/>+ collisions,<br/>20 sub-steps a frame"] --> J["judge: reader +<br/>every shape within 2 px"]
    M --> J
    S --> W["walls only<br/>(G5b's physics)"] --> J
```

The world is the same box, the same shapes and speeds, with four changes, all in
`pictures/bounce.py` behind a fact's `motion: collide`, so every G5b number is unchanged:

* **Contact** is at `CONTACT` = 18.5 px between centres, a little more than two shapes need (a
  square's corner reaches 1.42 radii, so two squares corner to corner need 16.3 px). Shapes
  therefore never touch on screen and the reader always counts them apart; a test holds every
  test clip to that.
* **Sub-steps**: the simulator moves in 20 steps a frame, so contact is found inside a frame,
  and only a pair that is still *approaching* collides, which stops a pair that has just
  bounced, and is still inside contact distance, from swapping back and sticking.
* **Two or three shapes** a clip (collisions need two), and the **first three frames are clean**:
  no wall, no collision, so three given frames read every velocity exactly. 62% of training
  clips have a collision, and nearly all a wall bounce too.
* **Held out**: purple triangles, and **triangles that collide**. Triangles are in training (11%
  of clips) but only ones that never meet another shape; physics does not depend on the shape,
  so a model that learned the rule rather than a picture of it carries it over.

The judge is G5b's: count, colour and shape right in every judged frame, and every drawn shape
within 2 px of the simulator. It is exact on the true clips in every group. A third baseline,
**walls only**, runs the bounce world's physics from the last two given frames: exactly right
whenever the shapes stay apart (100% on those seen clips), right on only ~6% of the clips where
two meet. Beating it on the colliding clips is what learning collisions means. The model is
`flow-bounce-shapes3` with the corpus and its latents changed (a test pins it), and the control
is that same three-frame bounce model, which has seen walls and never a collision, judged on the
same collide clips (`--world collide`), paired clip by clip.

```bash
python -m aksharallm.pictures bounces --world collide             # data/vision/collide48k, ~15 min
python -m aksharallm.pictures bounce-read --world collide         # judge exact, three baselines
python -m aksharallm.pictures video-latents ae-shapes --corpus data/vision/collide48k \
    --out data/pictures/latents-ae-shapes-collide48k
scripts/audio.sh flow-collide-shapes
python -m aksharallm.pictures bounce-report flow-collide-shapes
python -m aksharallm.pictures bounce-report flow-bounce-shapes3 --world collide   # writes -on-collide
python -m aksharallm.pictures bounce-compare logs/pictures/bounce-flow-bounce-shapes3-step29999-g1-on-collide.json \
    logs/pictures/bounce-flow-collide-shapes-step<N>-g1.json
```

A report in the collide world splits seen clips by whether two shapes meet in the judged frames
(`colliding` / `apart`) rather than by whether they bounce, since nearly all do.

**Measured before training (2026-12-01).** The 1,140 test clips (900 seen, of which 547 have a
collision in frames 4-8 and 353 do not; 120 purple triangles; 120 colliding triangles):

| seen clips | true clips through ae-shapes | walls only | straight on | flow-bounce-shapes3 (never saw a collision) |
|---|---|---|---|---|
| apart (353) | 100% | **100%** | 1.7% | 81.3% (median 1.41 px) |
| colliding (547) | 100% | **4.0%** | 0% | **2.9%** (median 6.70 px; looks right 22.7%) |
| held out: triangles colliding | 100% | 3.3% | 0% | 0.8% (median 10.2 px) |

The autoencoder loses nothing (the ceiling is 100% in every group), so every miss is the model's.
The bounce model does in this world exactly what it did in its own wherever the shapes stay apart
(81%, against 84.5% on its own non-bouncing clips), and fails in two ways where they meet: its
error grows from 0.7 px to 10 px over the five judged frames, about what passing through each
other costs, and only 23% of the colliding clips *look* right in every frame, because its corpus
never put two shapes this close and it draws them merged or miscounted. It does worse than the
walls-only physics (2.9 vs 4.0%).

**Measured (2026-12-01, by day):** `flow-collide-shapes`, 30k steps in 2 h 55 min (0.32 s/step),
val 0.132 and still falling (the bounce model ended at 0.071 on the easier world). Paired clip by
clip against the bounce-only model on the same 1,140 clips:

| clips | bounce-only model | collide model | collide only / bounce only | p |
|---|---|---|---|---|
| seen (900) | 33.7% | 30.3% | 36 / 66 | 0.004 |
| · colliding (547) | 2.9% | 3.3% | 11 / 9 | 0.82 |
| · apart (353) | 81.3% | 72.2% | | |
| held out: purple triangles | 30.0% | 28.3% | 3 / 5 | 0.73 |
| held out: triangles colliding | 0.8% | 1.7% | 1 / 0 | 1.0 |

By the 2 px rule it learned nothing: colliding clips 2.9 → 3.3%, under the walls-only physics'
4.0%, and it got worse on clips whose shapes stay apart. That verdict hides what it did learn.
It *draws* colliding clips right now (looks right 22.7 → **98.7%**: two shapes close together are
drawn apart and counted), and its error on colliding clips grows to 7.9 px by frame 8 against the
control's 10.1. The question the 2 px rule cannot answer is whether the shapes turn the right way
at all. So the report now asks it (`follows`): in every judged frame where a collision has put the
true path and the pass-through path (the walls-only physics, shapes passing through each other) at
least 3 px apart, are the drawn shapes closer to the physics?

| after-collision frames, closer to the physics than to passing through | bounce-only | collide model |
|---|---|---|
| seen colliding clips | 2.6% of 468 frames | **94.4%** of 1,606 |
| held out: purple triangles | 0.0% of 76 | 41.4% of 162 |
| held out: triangles colliding | 3.7% of 134 | **43.8%** of 267 |

(The control has fewer usable frames because a frame with the wrong number of shapes has no
positions to compare.) Followed frame by frame after the first collision, the bounce model's
shapes sit 1.2 → 1.7 px from the pass-through path and 4 → 22 px from the physics: it slides the
shapes through each other. The collide model's sit 2.1 → 10.1 px from the physics and 5.9 → 21.9
from passing through.

So it learned **which way shapes turn when they meet, but not the outgoing velocity to a pixel**:
its error after a collision grows ~2 px a frame, where after a wall it grew ~0.2. A wall
reflection flips one component of one velocity; a collision's outcome depends on the angle of
contact, a sub-pixel quantity read off three 64x64 frames, and changes both shapes at once. And
it learned it **for the shapes it saw collide**: triangles, which training showed but never
colliding (and so never close together), follow the collision in 44% of frames and look right in
only 62.5%. The rule did not come out independent of shape, unlike the wall bounce, where circles
off the top wall did as well as seen clips. The obvious next arms: more steps (val was still
falling), the 4-given-frames setting, or a corpus where every shape collides with one held out
differently (a colour rather than a shape), which separates "never saw this shape collide" from
"never saw this shape close up".

![true clips above, drawn below: colliding clips](img/flow-collide-shapes.png)

One bookkeeping note: `follows` was added after the queue's reports were written, so both collide
reports were re-made with it (same seed and clips; every other number identical).

### Longer, and a held-out angle (2026-12-01)

Two follow-ups, each one change from `flow-collide-shapes` (a test pins both):

* **`flow-collide-shapes-long`: 60,000 steps instead of 30,000.** Its val was still falling at
  30k. If the colliding clips within 2 px move well above 3%, the outgoing velocity was a matter of
  training; if they do not, it is the model's size or the latent, as moving shapes taught (size,
  not steps). Paired with `flow-collide-shapes` on the same clips.
* **`flow-collide-angle-shapes`: a held-out collision angle.** The obvious transfer test, holding
  out a colour from collisions the way the triangles were held out, has the triangles' confound
  built in: every shape in a clip shares one colour and one shape, and in this world two shapes
  that come close always collide, so a colour held out of collisions is also a colour never seen
  close up. The `collide-angle` world (same physics, a test pins it) instead lets every shape and
  colour collide in training and holds out **near-vertical collisions**, one shape hitting another
  from above or below (the line between their centres within 20° of vertical; the simulator labels
  those contacts `shape-v`). The held-out clips' shapes are ones training saw collide and close
  up, so a miss there is about the rule. The control is `flow-collide-shapes`, which did see such
  collisions, judged on the same clips (`--world collide-angle`). The judge is exact on the true
  clips; walls only gets 2.5% of the held-out group.

```bash
scripts/audio.sh flow-collide-shapes-long
python -m aksharallm.pictures bounce-report flow-collide-shapes-long
python -m aksharallm.pictures bounces --world collide-angle         # data/vision/collide-angle48k
python -m aksharallm.pictures video-latents ae-shapes --corpus data/vision/collide-angle48k \
    --out data/pictures/latents-ae-shapes-collide-angle48k
python -m aksharallm.pictures bounce-report flow-collide-shapes --world collide-angle    # control
scripts/audio.sh flow-collide-angle-shapes
python -m aksharallm.pictures bounce-report flow-collide-angle-shapes
```

**Measured: twice the steps (2026-12-01, by day).** `flow-collide-shapes-long`, 60k steps in
5 h 41 min, val 0.111 and flat over its last 5k steps (best at step 57,000, the checkpoint
scored). Paired clip by clip with the 30k model on the same 1,140 clips:

| clips | 30k steps | 60k steps | 60k only / 30k only | p |
|---|---|---|---|---|
| seen (900) | 30.3% | **38.3%** | 89 / 17 | 6e-13 |
| · colliding (547) | 3.3% | **6.9%** | 24 / 4 | 0.0002 |
| · apart (353) | 72.2% | **87.0%** | | |
| held out: purple triangles | 28.3% | 30.8% | 7 / 4 | 0.55 |
| held out: triangles colliding | 1.7% | 1.7% | 0 / 0 | – |

| | 30k steps | 60k steps |
|---|---|---|
| follows the collision, seen | 94.4% | **97.8%** |
| follows the collision, triangles colliding | 43.8% | 50.2% |
| median px from the physics, colliding clips, frames 4 → 8 | 0.7 1.1 2.5 4.9 7.9 | 0.7 1.0 1.8 3.5 **5.6** |
| colliding clips within 1 / 2 / 3 / 4 px | 0.5 / 3.3 / 10.1 / 17.2% | 0.7 / 6.9 / 18.6 / 31.6% |

Training was part of the gap: twice the steps doubled the colliding clips within 2 px (now above
the walls-only physics' 4.0%), cut the error after a collision by about 30% and lifted the apart
clips past the bounce-only model (87% against 81%). It did not close the gap: 93% of colliding
clips still leave 2 px somewhere, the error still grows ~1.2 px a frame after a collision against
~0.2 after a wall, and val had flattened, so more steps of the same model would buy little more.
And it did **nothing for the triangles**: colliding triangles 1.7% → 1.7%, following the collision
in half their frames. More training sharpened what the model had seen; it did not carry it to a
shape never seen colliding. The angle run asks whether that is the shape or the rule.

![true clips above, drawn below: colliding clips, 60k steps](img/flow-collide-shapes-long.png)

**Measured: a held-out angle (2026-12-01/02).** `flow-collide-angle-shapes`, 30k steps in 2 h 48
min (val 0.117). The 1,140 clips of the angle world, paired with `flow-collide-shapes`, which did
see near-vertical collisions (and never saw triangles collide; in this world they do):

| clips | control (saw vertical collisions) | angle model (never saw one) | angle only / control only | p |
|---|---|---|---|---|
| seen (900), within 2 px | 30.1% | 28.1% | 43 / 61 | 0.10 |
| · colliding (512) | 3.1% | 3.3% | 10 / 9 | 1.0 |
| · apart (388) | 65.7% | 60.8% | | |
| held out: purple triangles | 28.3% | 17.5% | 1 / 14 | 0.001 |
| held out: **vertical collisions** | 2.5% | 0.8% | 0 / 2 | 0.5 |

| follows the collision | control | angle model |
|---|---|---|
| seen colliding | 86.4% | 95.4% |
| purple triangles | 41.4% | **91.6%** |
| **vertical collisions** | 85.6% | **91.1%** |

Ceiling through the autoencoder 100% in every group; walls only gets 3.3% of the vertical group.

**The rule transferred to an angle it never saw.** A model that never trained on a near-vertical
collision turns the shapes the right way after one in 91% of frames, as often as after the
collisions it did see (95%), and more often than the control that trained on them (86%, which
loses frames to the triangles it never saw collide). Within 2 px neither model gets the vertical
group (0.8 and 2.5%, too few to tell apart): the outgoing velocity is the open problem at every
angle, and its error after a held-out collision grows a little faster (9.3 px by frame 8 against
7.7 for seen collisions).

**And it settles the triangles.** Here triangles collide in training, and purple triangles,
held out only as a colour-and-shape pair, follow the collision in 92% of frames (they *look*
right in 96%), against 41–50% in the collide world where triangles never collided. So the
collide world's triangle failure was about **never having seen that shape collide, and so never
close up**, not a rule that failed to generalise. One number goes the other way and is not
explained: purple triangles within 2 px are worse for the angle model (17.5% against 28.3%,
1–14), mostly on clips where they stay apart (its apart clips are also lower, 60.8% against
65.7%), so its drawing of where shapes are is a little less exact while its physics is better.

![true clips above, drawn below: the held-out angle](img/flow-collide-angle-shapes.png)

What is left is the same everywhere: shapes turn the right way, and the outgoing speed is read
about 1–2 px a frame wrong. The next lever is precision, not data: a finer latent, a bigger model
(which fixed counting in G5), or more frames after contact.

### A bigger model, and what the pixels allow (2026-12-02)

Not a finer latent: the shapes autoencoder already carries these clips exactly (ceiling 100%,
0.31 px at worst), and G3's finer VQ latent was the harder one to learn. So the next arm is size.
`flow-collide-shapes-big` widens the transformer 512 → 768 (12 heads, head size 64 kept) and
changes nothing else (a test pins it): 86M parameters against 39M, about 2.2× the compute per
step. That makes `flow-collide-shapes-long` (60k steps of the 39M model) a matched-compute
control for free, the question G5 answered for counting with size, not steps:

```bash
scripts/audio.sh flow-collide-shapes-big
python -m aksharallm.pictures bounce-report flow-collide-shapes-big
python -m aksharallm.pictures bounce-compare logs/pictures/bounce-flow-collide-shapes-long-step57000-g1.json \
    logs/pictures/bounce-flow-collide-shapes-big-step<N>-g1.json
```

Memory is estimated at ~19–20 GB of 24 (activations scale with width and head count, both 1.5×),
so it trains only with the card to itself.

**Measured (2026-12-02, by day):** 19.0 GB as estimated, 0.54 s/step (1.7× the 39M model, not the
2.2× estimated), 30k steps in 4 h 43 min, val 0.116 (best step 29,000). So it had about 83% of the
60k run's GPU time, not the same: the compute comparison slightly favours the smaller model.

| clips within 2 px | 39M, 30k steps (2 h 55 m) | **86M, 30k steps (4 h 43 m)** | 39M, 60k steps (5 h 41 m) |
|---|---|---|---|
| seen (900) | 30.3% | 35.1% (68 / 25 vs 30k, p 1e-5) | 38.3% (vs big 55 / 26, p 0.002) |
| · colliding (547) | 3.3% | 5.5% (18 / 6, p 0.02) | 6.9% (vs big 17 / 9, p 0.17) |
| · apart (353) | 72.2% | 81.0% | 87.0% |
| held out: triangles colliding | 1.7% | 0.8% | 1.7% |
| follows the collision (seen / triangles) | 94.4 / 43.8% | 95.5 / 56.1% | 97.8 / 50.2% |

Size helps per step, as steps do, and neither changes the picture: every arm keeps 3–7% of
colliding clips within 2 px. Unlike counting in G5, size did not beat steps.

**So is the outgoing speed even readable?** A fourth baseline answers it: **from pixels**
(`from_pixels`), the exact simulator started from what the three given *true* frames show, each
shape's blob centre, a straight line fitted through them (least squares: rendered centres are
whole-pixel-ish, and two frames alone misread the speed; that version gets 49%), and each shape's
centroid offset undone (`centroid_offset`: a triangle's blob centre is 1.9 px below its nominal
centre, and walls reflect the nominal centre; without it triangles score 5%). It is held to the
true clip's blob centres, as a drawing is.

| clips within 2 px | walls only | **from pixels** | best model |
|---|---|---|---|
| seen, colliding | 4.0% | **74.8%** | 6.9% |
| seen, apart | 100% | 97.2% | 87.0% |
| held out: triangles colliding | 3.3% | 58.3% | 1.7% |
| angle world: vertical collisions | 3.3% | 67.5% | 0.8–2.5% |

The frames carry the outgoing velocity: a physicist who could see only these pixels keeps three
in four colliding clips within 2 px. The models keep one in fifteen. **The limit is what the model
learns, not what the frames show**, and neither size nor steps has moved it much. The column is in
every collide report now (backfilled into the earlier ones; it depends on the true clips only).

![true clips above, drawn below: colliding clips, 86M](img/flow-collide-shapes-big.png)

The lever not yet tried is data: G1's counting was fixed by eight times the pictures, not by size.
The collide corpus is 48k clips, each seen ~40 times in 30k steps.

### Four times the data (2026-12-03)

`flow-collide-shapes-192k` is `flow-collide-shapes` with a 192,000-clip corpus (same seed, so the
first 48,000 clips are the same ones) and its latents, nothing else changed (a test pins it): the
same 30k steps, so each clip is seen ~10 times instead of ~40. Paired with the 30k model (same
steps) and the 60k one.

```bash
python -m aksharallm.pictures bounces --world collide --n 192000 --out data/vision/collide192k
python -m aksharallm.pictures video-latents ae-shapes --corpus data/vision/collide192k \
    --out data/pictures/latents-ae-shapes-collide192k
scripts/audio.sh flow-collide-shapes-192k
python -m aksharallm.pictures bounce-report flow-collide-shapes-192k
```

If the colliding clips move well past 7% within 2 px, the model had been memorising collisions
rather than learning them; if not, the limit is the architecture's reading of contact geometry.

**Measured (2026-12-03, night window; the report ran by hand in the morning, after the queue's
attempt ran out of memory when an Ollama model reloaded between its card check and the launch):**
30k steps in 2 h 54 min, val 0.129 (48k clips: 0.132).

| clips within 2 px | 48k clips, 30k steps | **192k clips, 30k steps** | 48k clips, 60k steps |
|---|---|---|---|
| seen (900) | 30.3% | 31.3% (47 / 38, p 0.39) | 38.3% (vs 192k 79 / 16, p 3e-11) |
| · colliding (547) | 3.3% | **2.7%** (8 / 11, p 0.65) | 6.9% (vs 192k 27 / 4, p 3e-5) |
| · apart (353) | 72.2% | 75.6% | 87.0% |
| held out: triangles colliding | 1.7% | 0.0% | 1.7% |
| follows the collision (seen / triangles) | 94.4 / 43.8% | 96.0 / 38.0% | 97.8 / 50.2% |

**Data bought nothing.** The model was not memorising collisions: four times the clips at the same
steps changes no number past noise. So every lever that scales the same model and objective has
now been tried (steps, size, data), and the best of them (twice the steps) keeps 6.9% of colliding
clips within 2 px where the exact physics from the same pixels keeps 75%. What is left is how
the problem is posed, not how much of it the model sees:

* **draw one frame at a time**: the flow model draws all five predicted frames at once, so the
  outgoing velocity after a contact must be inferred jointly with every later frame; a rollout
  (frame k+1 from frames up to k) turns a collision into one step of local physics;
* **predict the state, then draw it**: a head that regresses each shape's position and velocity
  (the quantities the simulator uses) beside the picture, so the loss sees a pixel of error as
  a pixel, where the latent's squared error barely does;
* **sampling**: guidance 1 and 50 Euler steps for all of the above; how much of the miss is the
  sampler's noise is unmeasured.

![true clips above, drawn below: colliding clips, 192k clips](img/flow-collide-shapes-192k.png)

### Bias or noise? Several draws per clip (built 2026-12-03)

Of the three, the last is checked first, because it needs no training and it decides between the
other two. A flow model does not output *a* clip. It draws one from a distribution, and a
different seed draws another. If the model's belief about the outgoing velocity is right *on
average* and the misses are the sampler scattering around it, then averaging several draws (or a
quieter sampler) fixes it and the problem is posed fine. If every draw makes the same mistake,
the belief itself is wrong, and only a change to what the model learns (the state head, the
rollout) can help.

`bounce-report --draws K` draws every test clip K times (draw k seeded `seed + k * 1000003`,
so **draw 0 is exactly the ordinary report**) and splits each shape's error, frame by frame, with
an identity rather than an estimate:

```
mean over draws |draw - truth|²  =  |average - truth|²  +  mean over draws |draw - average|²
           one draw²             =        bias²          +            spread²
```

```mermaid
flowchart LR
    C["a test clip<br/>(3 given frames)"] --> D0["draw 0"] & D1["draw 1"] & Dk["… draw K-1"]
    D0 & D1 & Dk --> R["read every shape's centre<br/>(draws that look right only)"]
    R --> M["match each draw to draw 0's order<br/>(never to the truth)"]
    M --> A["average = the consensus"]
    A --> J["judged like a drawing:<br/>every shape within 2 px"]
    M --> S["spread: draws vs their average"]
    A --> Bi["bias: average vs the physics"]
```

It writes two reports on the same clips and seed: `…-draws8-first.json` (draw 0 alone) and
`…-draws8.json` (the consensus, with `noise` and `best_of`). `bounce-compare` pairs them, which is
the controlled pair: the same checkpoint, the one change being the predictor. Read the noise
table's **spread share** (spread² ÷ one draw²) on the colliding row: near 100% means averaging
fixes it, near 0% means the model believes the wrong thing. `best of K` (any one draw right) is an
oracle that needs the truth to pick, printed only to say whether a right answer is ever drawn at
all. Two things keep the consensus honest: draws are matched to *draw 0's* order, so the truth
never chooses which blob is which, and only draws that look right (count, colour, shape) are
averaged, so a missing shape cannot drag a centre. The same night also runs the single draw at
25 and 200 Euler steps (default 50) and at guidance 2, paired against the default report.

```bash
python -m aksharallm.pictures bounce-report flow-collide-shapes --draws 8 --device cuda
python -m aksharallm.pictures bounce-compare <…-draws8-first.json> <…-draws8.json>
python -m aksharallm.pictures bounce-report flow-collide-shapes --steps 200 --device cuda
```

On the CPU one draw of the 1,140 clips takes about 4 hours (32 clips: 392 s), so this is a night
job (`logs/queue/noise-1204.sh`, Fri 12-04 00:30). A three-clip CPU smoke of the whole path put
the colliding frames' spread share at 39% with two draws: a hint that most of the miss is
belief, not noise, to be settled by the full run.

**Measured (night of 12-04, `logs/queue/noise-1204.log`).** The sampler's settings do nothing:
25 or 200 Euler steps and guidance 2 against the default report are all within noise (every row
p >= 0.125; seen 30.3% vs 30.2 / 29.9 / 29.8%). Averaging draws does a lot:

| model | seen, draw 0 → consensus of 8 | colliding | best of 8 (oracle), colliding | spread share, colliding |
|---|---|---|---|---|
| flow-collide-shapes (30k) | 30.3 → **41.7%** (115–13, p 1e-21) | 3.3 → **10.1%** (40–3, p 3e-9) | 12.2% | 43% |
| flow-collide-shapes-long (60k) | 38.3 → **46.6%** (90–16, p 1e-13) | 6.9 → **15.2%** (54–9, p 6e-9) | 21.8% | 41% |

A single draw's squared error on colliding frames is about 60% belief and 40% sampler noise
(spread share 0.41–0.44 for both models, and the same on clips where shapes stay apart). So
both are real: averaging eight draws more than doubles the colliding clips within 2 px, and the
consensus still sits far below the from-pixels 75%, because most of the miss is what every draw
agrees on. By frame 8 of a colliding clip the 60k model's average is still 4.6 px from the
physics (spread 4.0 px).

### A state head (built 2026-12-03)

If the night run says the miss is mostly bias, sampling differently will not fix it; what the
model learns has to change. The cheaper of the two remaining ideas is built, ready for the queue,
as one key on `flow-collide-shapes`: `flow.state_weight: 1.0` (`configs/flow-collide-shapes-state.yaml`,
a test pins that nothing else differs).

A small head (`FlowModel.state_head`: LayerNorm, two linear layers) averages each frame's hidden
states and reads out three slots of four numbers: a shape's centre and its velocity (the
displacement since the previous frame), in units of 8 px about the picture's centre. The answer
comes from the simulator (`bounce.clip_state`, all 48k clips replayed once in 53 s and cached as
`state.npy` beside the latents). Its loss is added to the velocity loss **on the same forward
pass**, at the same noisy input and time, so the transformer that draws is the one that has to
carry the physics as numbers. At a small t the predicted frames are almost pure noise, so the head
can only answer from the three given frames: it is asked to *compute* the collision, not to read
it off a picture.

```mermaid
flowchart LR
    X["3 given frames +<br/>5 noisy frames, time t"] --> T["transformer<br/>(shared)"]
    T --> V["velocity head<br/>→ the drawing (unchanged)"]
    T --> P["each frame's states,<br/>averaged"] --> H["state head:<br/>3 slots × (centre, velocity)"]
    S["simulator<br/>clip_state"] --> L["state loss: best<br/>shape → slot assignment,<br/>one per clip"]
    H --> L
    V --> F["velocity loss"]
    F & L --> Sum["loss = velocity + 1.0 × state"]
```

Shapes have no order, so `state_loss` tries all six assignments of true shapes to slots and keeps
the cheapest, **one assignment for the whole clip** (a slot that could swap shapes at the collision
would never have to know which way each went: lesson 41 breaks exactly that), and a clip of n
shapes is read from the **first n slots** (an assignment that leaves a real slot matched to "no
shape" is refused), so a reader knows which slots to believe.

Three things keep the pair honest:

* **val is still the velocity loss alone.** `evaluate` returns the flow term and logs the head's
  as `val_state`; "best" is chosen on what the control's 0.132 measures.
* **The drawing is unchanged by asking.** `sample(states=[…])` reads the head once, at the step
  nearest t = 0.5 (where logit-normal training spent most of its times), on the model's own
  half-drawn clip, and under guidance from the captioned half. A test asserts the drawing is
  identical whether the head is read or not.
* **The head is judged like a drawing.** `bounce-report` on a state-head model adds a
  **state head** column: the first `count` slots, moved by the shape's centroid offset, against
  the true clip's blob centres, every judged frame within 2 px. The truth fed in as the head's
  reading scores 100% (positive control). `bounce-compare R R --b-head` pairs a model's drawings
  against its own head.

How the result was meant to be read, against the control's 3.3% of colliding clips within 2 px and the
from-pixels 75%:

| state head column | drawings | reading |
|---|---|---|
| high | still low | the model knows the physics and the drawing loses it: next, draw *from* the numbers (a rollout, or the state as a condition) |
| high | up too | asking for the numbers was the fix |
| low | low | the transformer does not learn the collision as posed; a frame-at-a-time rollout is the remaining change |

```bash
scripts/audio.sh flow-collide-shapes-state
python -m aksharallm.pictures bounce-report flow-collide-shapes-state --device cuda
python -m aksharallm.pictures bounce-compare <flow-collide-shapes report> <its report>
python -m aksharallm.pictures bounce-compare <its report> <its report> --b-head
```

Cost: the head is 0.27M parameters on 39.3M and one more small matmul; a 21-step CPU smoke ran at
the control's speed. The training line splits the loss (`loss 3.91 = flow 2.19 + 1 x state 1.71`
at step 0), and val prints the head's error in pixels per number. Trained the night of 12-05 (below).

**Measured (night of 12-05, `logs/queue/state-1205.log`): it failed, and the head is why.**
30k steps, same seed and data as the control. The drawings: seen **0.2%** within 2 px against the
control's 30.3% (0–271, p 5e-82), colliding 0.0%, purple triangles 0.0%. The head itself: seen
0.3%, colliding 0%. Val (the velocity loss alone) **0.251 against 0.131**, about twice the
control's from step 500 to the end, while `val_state` fell to 0.0067 (about 0.65 px per number).

A head that accurate on validation and that wrong in a report looked like a readout bug. It is
not one. Probing the trained checkpoint on 96 test clips (true clips, their latents noised to a
chosen t, the head read and judged by `head_verdict`):

| predicted frames at t | 0.0 (pure noise) | 0.1 | 0.25 | 0.5 |
|---|---|---|---|---|
| head within 2 px | 2.1% | 2.1% | 43.8% | 85.4% |
| median worst error | 9.3 px | 7.2 px | 2.1 px | 1.1 px |

and the simulator's own state through the same judge scores 100%. **The head learned to read the
shapes off the half-noised predicted frames, not to predict them.** Logit-normal times put almost
no training at t near 0, where the frames carry no answer, so the "can only answer from the given
frames" case in the design above was almost never trained. At sampling time, the frames it reads
are the model's own half-drawn clip, so it reads back the model's drawing (9–15 px off at every
Euler step of a traced sample), which is why its column matches the drawings'.

The drawings broke for a second reason: the gradient. The run's gradient norm sat at 1.3–1.4 all
run (control 0.26) against `grad_clip: 1.0`, so every step was clipped and the state term, small
as a loss, set the step's direction. The velocity model got a fraction of its learning rate.

Both point at the same change for a second try: train the head only where it cannot read, the
clips of a batch whose predicted frames are given at t = 0 (pure noise) and read it at the
sampler's first step, with a weight small enough that the clip stops binding.

**Second try (built 2026-12-05, run the 12-06 night window; measured below).** One more key,
`flow.state_t0`: the share of each batch put at t = 0, and the only rows the state loss reads.
`configs/flow-collide-shapes-state0.yaml` is the control with two keys changed (a test pins
them): `state_weight: 0.1`, `state_t0: 0.25`.

```mermaid
flowchart LR
    B["a batch of 64 clips"] --> Z["16 clips at t = 0:<br/>given frames + pure noise"]
    B --> O["48 clips at logit-normal t"]
    Z & O --> T["transformer (shared)"]
    T --> V["velocity loss: all 64"]
    T --> H["state loss: the 16 only<br/>(nothing to read, so it must predict)"]
```

* **What the head may see.** In those rows the predicted frames are exactly the noise, so
  changing the answer does not change the head's input at all; a test asserts exactly that, and
  that the other rows' readings do not enter the state loss.
* **Where it is read.** `sample` reads a `state_t0` model at its first step (t = 0), the
  condition it was trained in, instead of halfway.
* **Validation.** `evaluate` now runs the velocity on its own pass with the control's noise and
  times, and the head on a second pass with its own noise, so val stays comparable with 0.132
  even though training moves rows to t = 0.
* **The one confound.** The t = 0 rows still train the velocity (t = 0 is the sampler's first
  step, so it is a real training point), so the velocity sees a little more of t = 0 than the
  control's. Weight 0.1 is chosen to stop the gradient clip binding; watch `grad_norm` in the
  step line against the control's ~0.26.

How to read it: a head column well above the first try's 0.3%, especially on colliding clips, is
the model predicting the physics from the given frames, and the from-pixels 75% is its ceiling.
Drawings back near the control's 30.3% say the gradient no longer swamps the picture.

```bash
scripts/audio.sh flow-collide-shapes-state0
python -m aksharallm.pictures bounce-report flow-collide-shapes-state0 --device cuda
python -m aksharallm.pictures bounce-compare <its report> <its report> --b-head
```

**Measured: the second try (2026-12-06, 30k steps, night window).** It worked where the first
failed. Same 1,140 test clips, paired, within 2 px in every judged frame:

| | control | first try | **second try (drawings)** | its state head |
|---|---|---|---|---|
| seen | 30.3% | 0.2% | **39.2%** | 36.4% |
| seen, colliding | 3.3% | 0.0% | **10.1%** | **16.6%** |
| held out: purple triangles | 28.3% | 0.0% | 30.0% | 19.2% |
| held out: triangles colliding | 1.7% | 0.0% | 0.8% | 0.8% |
| follows the collision (seen) | 94.4% | | 98.4% | |

* **Against the control:** seen 99-19 (p 3e-14), colliding 42-5 (p 2e-8). At 30k steps this
  matches the 60k control (38.3% seen) and beats it on colliding clips (6.9%). Held-out shapes
  did not move (purple triangles 6-4, p 0.75).
* **The head beats its own drawings on colliding clips**, 16.6% vs 10.1% (56-20, p 4e-5), and
  is behind them on seen clips overall (82-107, p 0.08) and on purple triangles (3-16, p 0.004).
  The physics after contact sits in the model's numbers better than in its pictures.
* **Training was healthy:** grad norm ~0.37 over the last 50 logged steps (control 0.21, first try
  5.2), so the clip no longer binds; val 0.157 vs the control's 0.131 (the t = 0 rows take a
  quarter of the velocity's batch), `val_state` 0.025.
* **Reading:** once the head cannot read the answer, predicting positions and velocities as
  numbers teaches the shared transformer the dynamics, and the drawings improve with it. The
  from-pixels ceiling (75% colliding) is still far away. Next levers: draw from the head's
  numbers (condition each frame on the predicted state), average draws on top of this model, or
  run it longer.

### Drawing from the numbers (built 2026-12-06, run by day 2026-12-07)

The second head's numbers were right on more colliding clips than the drawings made from the
same forward pass. So the next run draws *from* them: `configs/flow-collide-shapes-cond.yaml` is
`flow-collide-shapes-state0` with one key changed (a test pins it), `flow.state_cond: true`.

```mermaid
flowchart LR
    G["3 given frames<br/>+ noise for 5"] --> P0["pass at t = 0<br/>state tokens empty"]
    P0 --> H["head: every shape's<br/>centre + velocity, frames 4-8"]
    H --> TK["15 state tokens<br/>(5 frames x 3 slots)"]
    TK --> S["50 Euler steps,<br/>every one sees the tokens"]
    G --> S
    S --> D["drawn frames 4-8"]
```

* **The tokens.** Every predicted frame gets one token per shape slot: a small network reads the
  slot's centre and velocity, plus that frame's embedding. The same network reads every slot and
  there is no slot embedding, so the tokens are a set (the head's slot order is arbitrary); an
  empty slot is one learned vector. A test permutes the slots and requires the same velocity.
* **Training.** The tokens hold the simulator's state with 1.5 px of noise on centres and half
  that on velocities, so the drawing learns to use the numbers without trusting them to the
  pixel; they are empty on 10% of rows and on **every head row**, since a head handed its own
  answer would learn to copy it (the first try's lesson again; a test, mutation-checked).
* **Sampling.** One extra pass at t = 0 with empty tokens reads the head exactly as it was
  trained, the first `count` slots of each clip are filled from it, and every Euler step is then
  conditioned on them.
* **Validation** gives the tokens the exact state, so this run's val is not comparable with the
  control's; the header says so.
* **`bounce-report --state-from truth`** fills the tokens from the simulator instead. That is not
  a result (the truth is not available at test time); it measures how closely the drawing follows
  the numbers it is given, which bounds what any better head could buy.

How to read it: if the drawings reach the head's 16.6% on colliding clips, drawing from the
numbers works and the head is the thing to improve; if they stay at state0's 10.1%, the drawing
does not use the numbers. The truth row says which: near 100% means the drawing follows numbers
faithfully.

```bash
scripts/audio.sh flow-collide-shapes-cond
python -m aksharallm.pictures bounce-report flow-collide-shapes-cond --device cuda
python -m aksharallm.pictures bounce-report flow-collide-shapes-cond --state-from truth --device cuda
python -m aksharallm.pictures bounce-compare <state0 report> <its report> [--a-head]
```

#### Measured: the drawing follows the numbers, and the head is now the whole problem

30,000 steps in 3 h 05 min (0.37 s/step, ~15 GB), run by day on 2026-12-07 after the first
night's launch died in the smoke test (the trainer's final validation was not handed the states;
fixed, and a test now reads every `evaluate` call). Gradient norm ~0.37 and the head's val
0.025, both state0's. Same 1,140 clips, within 2 px in all five judged frames, paired:

| | control | state0 drawings | state0 head | **cond drawings** | cond head | cond, **true** numbers |
|---|---|---|---|---|---|---|
| seen | 30.3% | 39.2% | 36.4% | **38.3%** | 31.8% | 77.9% |
| colliding | 3.3% | 10.1% | 16.6% | **12.1%** | 13.7% | 66.4% |
| apart | | | | 79.0% | 59.8% | 95.8% |
| purple triangles | 28.3% | 30.0% | 19.2% | **27.5%** | 20.0% | 45.8% |
| triangles colliding | 1.7% | 0.8% | 0.8% | **1.7%** | 0.8% | 13.3% |

* **Against the control** it is as good as state0 was: colliding 3.3 → 12.1% (52–4, p 1e-11),
  seen 30.3 → 38.3% (105–33, p 6e-10).
* **Against state0's drawings, no real gain**: colliding 10.1 → 12.1% (29–18, p 0.14), seen
  39.2 → 38.3% (p 0.49). It did **not** reach state0's head: colliding 16.6 vs 12.1% (52–27,
  p 0.007 the other way).
* **The drawings now follow their own head**: colliding 12.1% drawn vs 13.7% from its numbers
  (p 0.35), where state0's drawings trailed its head by 6.5 points. The mechanism works; this
  run's head simply came out weaker than state0's (13.7 vs 16.6% colliding), so there was less
  to follow. One seed each: a 3-point difference between two heads is within what a reseed moves.
* **Given the true numbers** (`--state-from truth`, an oracle, never a result) the same model
  draws 66.4% of colliding clips within 2 px and **100% within 4 px**, against the from-pixels
  physics' 74.8%; held-out triangles colliding go 1.7 → 13.3% and follow the collision on 95% of
  frames. The drawing is no longer the limit.

**So the open problem has moved into the head**: its numbers are right on 13.7% of colliding
clips where the same frames hold the answer for 74.8% (the from-pixels physics). The drawing
can turn good numbers into a good clip; what it cannot do is get them. Levers left: a head that
reads the given frames more directly (e.g. regressing the given frames' own centres first, then
rolling them forward), averaging several head reads (the bias/noise result says single draws
carry ~40% noise), or training the head longer than the drawing.

#### Averaging the head's readings: nothing to average (2026-12-07)

`bounce-report --head-reads K` reads a `state_t0` head K times at t = 0, each time with the
same given frames and fresh pure noise in the predicted ones (reading 0 is the drawing's own
noise, so K = 1 is the old sampler exactly), matches every reading to the first slot by slot
(`align_reads`: one assignment per clip, among the shapes that exist, never against the truth)
and averages them (`read_head`). A `state_cond` model then draws from the average. No training;
three reports in 23 minutes on the card. Within 2 px, colliding clips:

| | 1 reading | 8 readings | 32 readings |
|---|---|---|---|
| cond, drawings | 12.1% | 12.1% (7–7) | 11.9% |
| cond, head | 13.7% | 13.3% (6–8) | 13.2% |
| state0, head | 16.6% | 16.6% (5–5) | |

Seen clips move by 12–19 clips each way out of 900 (p ≥ 0.70). **The head's readings barely
differ from one noise to the next**, so there is nothing for an average to remove: its error is
almost all bias. That is what the `state_t0` training asks for (the head learns to answer from
the given frames and ignore the pure-noise future), and it is the opposite of the drawings,
where averaging eight *draws* doubled the colliding clips. So the head has to get better
numbers, not steadier ones: reading the given frames more directly, or training it longer.

### Find, then carry forward (built + run 2026-12-07)

Averaging said the head's error is bias. A diagnostic said where: on the **given** frames, which
are clean and in front of it, the head is already 1.3–1.6 px off, before it has predicted
anything. It reads the *average* of each frame's 64 patch states, and an average has thrown away
which patch a shape is in. So the numbers are now made in two steps, each small and measured on
its own (`pictures/rollout.py`, trained by `pictures/train_rollout.py` beside the frozen flow
model, minutes on the card):

```mermaid
flowchart LR
    G["3 given frames"] --> F["frozen flow model<br/>patch states, t = 0"]
    F --> R["shape reader<br/>per patch: is a shape here? where in the patch?"]
    R --> L["straight-line fit<br/>position + velocity"]
    L --> D["learned dynamics<br/>pairs of shapes, 5 sub-steps a frame"]
    D --> S["centres + velocities<br/>for frames 4-8"]
    S --> C["state_cond model<br/>draws from them"]
```

* **The shape reader** looks at every patch: a logit for "a shape's centre is here" and an offset
  inside the patch. It takes the `count` strongest patches, never two neighbours. On the given
  frames it is off by **0.31 px** (median of the worst frame), against the head's ~1.5.
  It takes the `count` strongest patches but never two that touch, since one shape lights up
  its neighbours too ([lesson 42](lessons/42-find-then-carry.md) lets it take them).
* **A straight-line fit** through the three readings (matched across frames) gives each shape's
  position and velocity.
* **The learned dynamics** is an interaction network: a message for every pair of shapes, then
  an update per shape. Its last layer starts at zero, so untrained it moves every shape in a
  straight line. It learns from the simulator's states, with half a pixel of noise on its start.
  The first version took one network step per frame, which is too coarse for a contact that
  happens partway through a frame. Its colliding clips came out 5.3% within 2 px even when
  started from the true state. Five sub-steps a frame (`rollout-collide-sub`) fixed that: the
  median worst error over five frames went 3.4 → 1.34 px.

`python -m aksharallm.pictures rollout-check RUN` takes the problem apart. It crosses a start
(the true state, or the reader's) with a way to roll forward (the exact simulator, or the learned
dynamics), and judges only the numbers, within 2 px in every predicted frame:

| | truth + exact | reader + exact | truth + learned | reader + learned | state head |
|---|---|---|---|---|---|
| seen | 100 | 74.8 | 71.2 | 55.1 | 30.7 |
| colliding | 100 | 64.0 | 55.2 | **36.6** | 12.4 |
| apart | 100 | 91.5 | 96.0 | 83.9 | 58.9 |
| purple triangles | 100 | 57.5 | 73.3 | 48.3 | 19.2 |
| triangles colliding | 100 | 45.0 | 53.3 | 25.0 | 0.0 |

`reader + exact` is the from-pixels physics again (74.8%), now reached by a learned reader. On
colliding clips, the reader's 0.3 px start costs 36 points and the learned dynamics costs 45.
Together they reach **36.6%, three times the state head**. On held-out triangles colliding, the
head gets none and the pipeline gets 25%.

**Drawing from these numbers.** `bounce-report flow-collide-shapes-cond --state-from rollout
--rollout rollout-collide-sub` fills the drawing model's state tokens from `reader + learned`.
Nothing is retrained. Within 2 px:

| | control | state0 | cond (own head) | **cond (rollout)** |
|---|---|---|---|---|
| seen | 30.3% | 39.2% | 38.3% | **45.2%** |
| colliding | 3.3% | 10.1% | 12.1% | **19.0%** |
| triangles colliding | 1.7% | 0.8% | — | **8.3%** |

These comparisons are paired, on seen / colliding / triangles colliding:

* vs the same model drawing from its own head: 106–44 (p 4e-7) / 64–26 (p 8e-5) / 8–0 (p 0.008).
* vs state0: 96–42 / 67–18 (p 8e-8) / 9–0 (p 0.004).
* vs the control: 157–23 / 89–3 / 8–0.

On colliding clips the drawings are within 1/2/3/4 px on 0.2 / 19.0 / 51.4 / 72.4%, and they
follow the collision on 94.6% of triangles colliding. **This is the best single draw so far**:
19.0% on colliding clips, against the previous 12.1%.

**The drawing now loses half of what its numbers carry**: colliding 19.0% drawn against 36.6% in
the numbers (113–17). Handed the *true* numbers, the same model drew 66.4% against 100. So
there are two places left to gain, and both are measured: draw more faithfully from given
numbers, and close the learned dynamics' gap to the simulator (55.2% against 100 from a true
start).

### Better dynamics: longer, or finer? (run by day 2026-12-08)

Two arms over the same reader, each at the same compute as the other and twice
`rollout-collide-sub`'s: `rollout-collide-long` (five sub-steps a frame, 120k steps) and
`rollout-collide-k10` (ten sub-steps a frame, 60k steps), both at batch 2,048 (free: the trainer
is launch-bound). `rollout-check`, colliding clips within 2 px, numbers only:

| | truth + learned | reader + learned | val, median worst px |
|---|---|---|---|
| sub (5 sub-steps, 30k) | 55.2 | 36.6 | 1.34 |
| long (5 sub-steps, 120k) | **46.3** | 33.5 | 1.34 |
| k10 (10 sub-steps, 60k) | 55.9 | **39.1** | 1.21 |

**Training longer made it worse on the clips that matter**, while its training loss kept falling
and its median error stayed put: the extra steps went to the easy, apart clips. Finer steps
helped a little on everything. Neither closed the gap to the exact simulator (100 from a true
start), so the dynamics network, not its training, is now the limit there.

The day queue (`logs/queue/rollout-1208.sh`) picked k10 and drew `flow-collide-shapes-cond`
from its numbers: colliding **19.0 → 22.5%** (41–22, p 0.02), seen 45.2 → 46.4% (p 0.24),
purple triangles 30.0 → 36.7% (p 0.02), triangles colliding 8.3 → 6.7% (p 0.69). The drawing
still keeps barely more than half of what it is handed: 22.5% drawn against 39.1% in the numbers
(111–20, p 2e-16), and on triangles colliding 6.7 against 31.7%.

**Next, queued for the night of 2026-12-09:** `flow-collide-shapes-cond-sharp`, the same model
trained with its state tokens noised by 0.3 px instead of 1.5, so it learns to trust them. It is
reported from the true numbers (the cond model: 66.4%) and from k10's, paired against cond
(`logs/queue/sharp-1209.sh`).

**Measured (night of 2026-12-09, 3 h 03 min):** given the **true** numbers it now draws
**100%** of colliding clips within 2 px (cond: 66.4%), 99.8% of seen clips, 99.2% of held-out
triangles colliding, and follows the collision in every frame; the median error is 0.5 px in
every frame, the latent's own floor. **So the noise in training was the whole reason the
drawing dropped its numbers: it had learned to treat them as a hint.** The drawing is no longer
the limit; the numbers are. The report from k10's numbers failed that night (the reader only
reads the hidden states of the model it was trained beside, and the report refused any other
drawer); `bounce-report --state-from rollout` now makes the numbers over the reader's own model
and hands them to whichever model draws, and the report runs again in the next night window.

**Measured (night of 2026-12-10): cond-sharp drawn from k10's numbers.** Same 1,140 clips, same
numbers, within 2 px in every judged frame:

| | cond, from k10 | **cond-sharp, from k10** | the numbers themselves | from pixels (exact physics) |
|---|---|---|---|---|
| seen | 46.4% | **53.4%** | 57.1% | 83.6% |
| colliding | 22.5% | **36.0%** | 39.1% | 74.8% |
| apart | | 80.5% | 85.0% | 97.2% |
| purple triangles | 36.7% | **42.5%** | 49.2% | 70.0% |
| triangles colliding | 6.7% | **25.8%** | 31.7% | 58.3% |

Paired, cond-sharp against cond: seen 111–48 (p 6e-7), colliding **90–16 (p 1e-13)**, purple
triangles 17–10 (p 0.25), triangles colliding 29–6 (p 1e-4). Against its own numbers: colliding
35–18 (p 0.03), seen 58–25. On colliding clips it is within 1/2/3/4 px on 3.7 / 36.0 / 63.4 /
79.9%, follows the collision on 99.4% of frames, and its median error grows 0.6 → 2.4 px from
frame 4 to 8.

**The drawing now keeps 92% of what it is handed** (36.0 of 39.1 on colliding clips; cond kept
58%), so this is the best single draw so far, and the whole remaining gap is in the numbers.
Splitting that gap on colliding clips (`rollout-check`): from a true start the learned dynamics
reaches 55.9% where the exact simulator reaches 100, and the reader's start alone costs 36
points (64.0% with exact physics). The two compound to 39.1%.

### Where the dynamics loses (measured 2026-12-10, CPU)

`python -m aksharallm.pictures dynamics-check rollout-collide-k10` (about two minutes on the CPU;
the Pictures tab's *Where does the dynamics lose?*). Every clip starts from the simulator's own
state at the last given frame, so the reader is out of it. Each clip's first collision (for a clip
with none, its first wall bounce) splits the rollout in two:

```mermaid
flowchart LR
    T["true state<br/>frame 3"] --> A["learned<br/>to the end"]
    T --> B1["learned<br/>to the frame before"] --> B2["exact simulator<br/>after"]
    T --> C1["exact simulator<br/>to the frame before"] --> C2["learned<br/>after"]
    T --> N1["exact, nudged by<br/>0.1 / 0.25 / 0.5 px<br/>at the frame before"] --> N2["exact simulator<br/>after"]
```

Every shape within 2 px of the simulator in every predicted frame, on nominal centres with shapes
matched by identity (so "learned" reads 57.2% here against `rollout-check`'s 55.9%, which reads
blob centres off the rendered clip), 900 seen clips:

| | n | learned | learned, then exact | exact, then learned | exact, nudged 0.1 px | 0.25 px | 0.5 px |
|---|---|---|---|---|---|---|---|
| colliding | 547 | 57.2% | 69.7% | 58.1% | 95.1% | 81.9% | 58.1% |
| wall only | 348 | 96.6% | 95.7% | 96.3% | 99.7% | 98.9% | 99.4% |

**A collision amplifies a small error; a wall does not.** Nudge the *exact* simulator's true
state by a quarter of a pixel at the frame before contact and it keeps 81.9% of colliding clips;
by half a pixel, 58.1%. The same nudges barely touch wall bounces. A wall's normal is fixed, but
a collision's normal is the line between the two centres, so a position error turns the whole
exchange. Holding colliding clips within 2 px for five frames needs the state right to about a
tenth of a pixel at contact.

That reading explains both halves of the gap:

* **The learned approach costs 30 points.** It arrives 0.36 px off at the frame before contact
  (median; 90th percentile 0.79), against 0.18 px on wall-only clips over the same frames. The
  shapes start to feel each other before they touch: the pair messages bend straight flight.
  (Disproved by the contact rerun, below: with pairs unable to act before contact the approach
  error grew to 0.41 px, and near walls too. It is in how one shape is carried, not the pairs.) A
  third of a pixel is exactly where the nudged simulator falls to ~70%, which is what "learned,
  then exact" scores.
* **The collision costs 42 points, and it is precision, not timing.** From the exact state one
  frame before, 92% of shapes turn in the right frame (6% a frame late, 2% not within two),
  making a median 97% of the turn. What is left is the velocity after it: 0.32 px/frame off along
  the line of centres and 0.18 across it, speed 0.13 px/frame slow, 3.1° in direction, against a
  true change of 7.7 px/frame. That 4% grows into 0.55 → 2.45 px over the five frames after the
  event. After a wall bounce the same numbers are 0.29 along and 0.04 across, and the error only
  grows 0.23 → 0.82 px.
* **The reader is caught by the same thing.** Its 0.31 px start is a quarter-pixel nudge, which
  is why reader + exact stops at 64%. Even perfect dynamics cannot get past roughly that from
  this reader.

### A dynamics that waits for contact (built 2026-12-10; diverged 12-11; rerun 12-12: stable, ties k10)

Both of the dynamics' losses come from what its pair messages are free to do: act before the
shapes touch, and push across the line of centres. `dynamics_kind: contact`
(`rollout.ContactDynamics`) takes those freedoms away and leaves every number to be learned:

```mermaid
flowchart LR
    P["pair (i, j)<br/>distance, approach speed,<br/>relative speed"] --> G["learned scalar g"]
    D["distance"] --> W["learned gate<br/>sigmoid((r0 - d) / w)"]
    G --> X(("x"))
    W --> X
    X --> U["v_i -= g u<br/>v_j += g u<br/>(u = line of centres)"]
    S["one shape's own state"] --> L["learned wall term"]
```

* **Equal and opposite, along the line of centres.** Momentum is kept and nothing acts across
  the line, whatever the network learns. `g` reads only quantities that are the same for `(i, j)`
  and `(j, i)`, so swapping two shapes swaps their outputs.
* **A learned contact gate.** A pair far apart cannot act. `r0` starts at 24 px and `w` at 2 px;
  the run learns where contact actually is.
* **Walls stay a learned per-shape term** that sees only the shape itself.
* **It starts straight**, as the free version does.

This is a physics-shaped prior, and it is deliberate: the simulator's rule (`g = (v_i - v_j) · u`
inside 18.5 px while approaching) has exactly this shape. What the network is still not told is
the distance, the size of the exchange, or when it happens.

`configs/rollout-collide-contact.yaml` is `rollout-collide-k10` with that one key changed (a test
pins it): same reader, ten sub-steps a frame, 60k steps at batch 2,048, same start noise. So
`dynamics-check`, `rollout-check` and the drawing from its numbers all pair with k10 directly.
A CPU smoke trained end to end. It runs in the night window (`logs/queue/contact-1211.sh`:
train, `rollout-check`, `dynamics-check`, `flow-collide-shapes-cond-sharp` drawn from its numbers,
paired against the same drawing from k10's). **What would say it worked:** the approach error at
contact falling from 0.36 px toward the 0.18 px seen near walls, the across error near zero, and
"learned" on colliding clips above k10's 57.2%. The ceiling from the reader stays near 64%.

**What happened (night of 2026-12-11): the run diverged, and nothing it saved can be scored.**
It trained like k10 for 12,500 steps, then the loss went 0.029 → 464 (step 13,000) → 7,655 →
NaN by step 14,000. It kept training on NaN until step 60,000 and saved those weights, so
`rollout-check`, `dynamics-check` and the drawing all read 0% (every number NaN). There is no
result here about contact, only about the run.

| validation, median worst error over 5 frames (px) | step 4,000 | 8,000 | 12,000 |
|---|---|---|---|
| k10 (free pair messages) | 3.58 | 2.21 | 2.28 |
| contact | 3.70 | 2.07 | 2.74 |

Before it blew up, it was **level with k10, not ahead of it** (k10 went on to 1.71 at step
20,000). It was also **2.3 times faster** a step (0.10 s against 0.23 s), because one scalar per
pair is cheaper than a message network. The loss was already spikier than k10's from step 3,500
(0.03 → 0.10 and back).

Two things let it fail this way, and both are worth fixing before it runs again:

* **Nothing in the contact term is bounded.** `g` is a plain linear output applied every sub-step
  (ten a frame), and the gate width `w` is `exp(log_w)` with no floor. A pair that ends up
  overlapping can be pushed harder each sub-step than the last; a gate that narrows toward a
  step function makes the gradient with respect to distance arbitrarily large. Gradient clipping
  at 1.0 limits a step's size, not a forward pass that has already overflowed.
* **The trainer keeps the last weights, not the best, and never checks for a non-finite loss.**
  `train_rollout.py` saves once, at the end. Every other trainer in the repo keeps a best
  checkpoint; this one did not need to while the free version was stable.

**Fixed 2026-12-11, and run again the night of 12-12** (`logs/queue/contact-1212.sh`, same config,
same checks; the diverged run is archived as `checkpoints/rollout-collide-contact.20261211-201416`
and its reports in `logs/pictures/archive/`):

```mermaid
flowchart LR
    L["loss"] --> F{"loss and<br/>gradient finite?"}
    F -- no --> K["skip the step<br/>(counted in the log)"]
    F -- yes --> S["clip to 1.0, step"]
    S --> V{"val every<br/>4,000 steps"}
    V -- "lowest so far" --> B["copy the weights<br/>(BestWeights)"]
    B --> E["at the end: save the best,<br/>never weights that are not finite"]
```

* **The exchange is bounded**: `g = G_MAX · tanh(raw / G_MAX)`, `G_MAX` one state unit (8 px/frame)
  per sub-step, more than a whole collision's exchange (median 7.7 px/frame) in one sub-step, so
  it limits nothing the physics needs.
* **The gate cannot become a step**: its width never falls below `W_MIN_PX` = 0.5 px.
* **`guarded_step`** skips any step whose loss or gradient norm is not finite (an infinite loss can
  have a finite gradient, so both are checked), and **`BestWeights`** keeps the weights with the
  lowest validation error; the trainer saves those, and `save_parts` refuses weights that are not
  finite. These apply to every rollout run, so a pairs run is protected too.

One difference from k10 to keep in mind when reading the result: k10 saved its last weights, and
this run saves its best by validation (k10's own val moved between 1.71 and 2.28 px over its last
40,000 steps). Validation clips are not test clips, so the comparison stays fair; it is a small
advantage, not a leak.

**What happened the second time (night of 2026-12-12): it trained cleanly and tied k10. The
structure bought nothing.** 60,000 steps in 2 h 42 min (0.16 s a step against k10's 0.24), **no
step skipped**, and the best validation was the last one (step 59,999, median 1.28 px, p90 4.05),
so the safeguards never had to act. k10 ended at 1.21 / 3.61, so even on validation it is
slightly behind.

| colliding clips, within 2 px in every predicted frame | k10 (free pair messages) | contact |
|---|---|---|
| true start + learned dynamics (`rollout-check`) | 55.9% | 55.8% |
| the same, nominal centres (`dynamics-check`) | 57.2% | 56.3% |
| learned to the collision, exact after it | 69.7% | 68.7% |
| exact to the collision, learned after it | 58.1% | 56.7% |
| reader start + learned dynamics | 39.1% | 36.0% (p 0.17) |
| drawn by cond-sharp from those numbers | 36.0% | 32.2% (p 0.07) |
| drawn, all seen clips | 53.4% | 49.0% (p 0.003) |

| at the first collision | k10 | contact |
|---|---|---|
| approach, px off one frame before | 0.36 | 0.41 |
| outgoing velocity error along the line of centres, px/frame | 0.32 | 0.39 |
| across it, px/frame | 0.18 | 0.15 |
| turns in the event's frame | 92% | 89% |

| at the first wall bounce | k10 | contact |
|---|---|---|
| approach, px off one frame before | 0.18 | 0.30 |
| outgoing velocity error along the wall's axis, px/frame | 0.29 | 0.45 (loses speed: signed -0.36) |
| wall-only clips, learned, within 2 px | 96.6% | 94.8% |

Read together:

* **The prior did its one guaranteed job.** Nothing acts across the line of centres except
  through the shapes' own motion, and that error fell (0.18 to 0.15 px/frame). It was the
  smallest of the three errors, so it moved nothing that the table measures.
* **The approach error did not come from pair messages acting at a distance.** With pairs unable
  to act outside the gate it is *larger* (0.41 px), and it grew near walls too (0.18 to 0.30),
  where no pair is involved. So the quarter pixel lost before contact is in how a single shape
  is carried forward and bounced, not in the pair term. The wall term, which here sees only the
  shape itself, is worse than k10's free one and loses speed at every bounce.
* **The exchange is not more exact for being one scalar.** Along the normal it is 0.39 px/frame
  against 0.32. Telling the network the shape of the rule did not tell it the size of the rule
  any more precisely.

So the dynamics is not limited by what its pair messages are free to do. Both versions sit at
the same place, about 56% of colliding clips from a true start, because the exact simulator
itself only manages 82% when nudged a quarter pixel before contact: what is left is precision,
and a network fitted by mean-squared error over mostly-easy frames reaches about a third of a
pixel and stops. k10 stays the dynamics to use; `rollout-collide-contact` is kept for the record.


### A sharper reader (built 2026-12-12, run the night of 12-13)

After the contact rerun, the biggest loss left is the reader's: started from its numbers, the
*exact* simulator keeps only 64% of colliding clips, against 100% from the true state. Its error,
0.31 px (median of each clip's worst given-frame centre), turns out not to be the reader's own
fault. It reads the flow model's patch states, and those come from the autoencoder's latent of
the given frames; that latent alone moves a shape's centre by up to ~0.3 px (the originals
through `ae-shapes` read back with a worst error of 0.31 px). No reader of those states can be
sharper than the latent it sits on.

The given frames themselves are sharper. Measured on 300 collide test clips, blob centres read
off the true frames (minus each shape's mean centroid offset) are:

| reading the given frames | per frame, median | per frame, p90 | worst over a clip, median |
|---|---|---|---|
| the hidden-state reader (`rollout-collide`) | | | 0.31 px |
| blob centres off the pixels | 0.12 px | 0.26 px | 0.24 px |
| the same, fitted as a straight line over the 3 frames (last frame) | 0.11 px | 0.24 px | |

And the simulator-from-pixels baseline, which is exactly this reading followed by the exact
physics, keeps 74.8% of colliding clips. The nudged simulator says how much more is there: 95%
at 0.1 px.

```mermaid
flowchart LR
    G["the 3 given frames<br/>(true pixels)"] --> M["foreground mask<br/>(colour left out)"]
    M --> C["PixelReader<br/>dilated CNN, one output a pixel"]
    C --> H["heat: is a centre nearest here?<br/>offset: where, within 1.5 px"]
    H --> R["the count strongest pixels,<br/>none within 4 px of another"]
    R --> L["straight line over 3 frames"]
    L --> D["k10's dynamics, unchanged"]
    D --> N["numbers for the drawing"]
```

`reader_kind: pixels` (`rollout.PixelReader`) is the same detector as before, moved onto pixels:

* **One output per pixel, no downsampling.** Six residual 3x3 blocks with dilations 1, 2, 4, 8,
  2, 1 see about 19 px each way, more than a shape (radius ~5.8 px). 126K parameters.
* **It reads the foreground mask, not colour.** Purple triangles are held out; a reader that saw
  colour could learn that purple never comes as a triangle. Shapes are hard-edged on a flat
  background, so the mask loses no position.
* **It is taught the nominal centre**, the one the physics moves, not the blob centre, so it
  learns each shape's centroid offset (a triangle's blob sits below its centre) instead of having
  it subtracted as an average.
* **The offset is taught at every pixel within 1.5 px of a centre**, not only at the nearest, so
  whichever of them wins the heat map, its offset was trained.
* **Training data is free**: every frame of the 45,600 training clips rendered once from the
  corpus's facts and seeds (20 s in a fork pool), 32 clips x 8 frames a step, and the best reader
  by validation is kept.

`configs/rollout-collide-sharp.yaml` changes the reader and nothing else: `dynamics_from` borrows
k10's dynamics exactly (a test pins the config against k10's), so in `rollout-check` the
truth+learned column must come out identical to k10's and every other difference is the reader's.
The trainer prints the blob-centre number on the same validation frames beside its own, as the
bar to clear. `rollout-check` records which reader made a result (`"reader": "pixels"`), and the
Pictures tab's table follows the rollout run picked above it.

This is a change in what the reader is allowed to see, and it is deliberate: the given frames are
the input the drawing is handed, and the simulator-from-pixels baseline already reads them. It
stops the reader from being bound to the flow model it was trained beside, too: any drawing model
can use it.

**What would say it worked:** given px well under 0.24 (the blob bar), reader+exact on colliding
clips from 64% toward the 75% of simulator-from-pixels and past it, reader+learned above k10's
39.1%, and the drawing from its numbers above 36.0%. It runs in the night window
(`logs/queue/sharp-1213.sh`: train, `rollout-check`, `flow-collide-shapes-cond-sharp` drawn from
its numbers, paired against the same drawing and numbers from k10).

#### Measured (night of 2026-12-13)

Training took 9.5 minutes on the card (6,000 steps). On validation the reader's worst given-frame
error went 0.241 → **0.235 px** by step 4,000 and stayed there (the kept weights). That is level
with the blob-centre bar of 0.24 on the same frames, not under it: a CNN taught the nominal
centre does as well as reading the blob and subtracting each shape's average offset, and no
better. A 1,200-step CPU check the evening before had already reached 0.236. On the 1,140 test
clips its median given-frame error is 0.23 px (0.18 on colliding clips), against the hidden-state
reader's 0.30.

`rollout-check`, the same clips as every earlier row. The truth columns came out **bit-identical
to k10's** per clip, as they must with the same dynamics, so every difference below is the reader's:

| within 2 px in every judged frame | k10 (hidden-state reader) | sharp (pixel reader) |
|---|---|---|
| colliding, reader + exact simulator | 64.0% | **77.7%** |
| colliding, true start + learned dynamics | 55.9% | 55.9% (identical) |
| colliding, reader + learned dynamics | 39.1% | **47.2%** |
| seen, reader + exact | 74.8% | 85.7% |
| seen, reader + learned | 57.1% | 65.2% |
| triangles colliding (held out), reader + exact | 45.0% | 69.2% |
| triangles colliding, reader + learned | 31.7% | 40.8% |

Paired over all 1,140 clips: reader + exact 190–37 (p 6e-26), reader + learned 144–43 (p 6e-14).
Reader + exact now beats the simulator-from-pixels baseline (77.7% against 74.8%), because the
reader is taught each shape's own centroid where the baseline subtracts one average offset.

Drawn by `flow-collide-shapes-cond-sharp` from these numbers, paired against the same drawing
from k10's:

| within 2 px, drawn | from k10's numbers | from the pixel reader's | paired |
|---|---|---|---|
| seen | 53.4% | **63.4%** | 123–33, p 2e-13 |
| colliding | 36.0% | **45.3%** | 80–29, p 1e-6 |
| purple triangles (held out) | 42.5% | 57.5% | 26–8, p 0.003 |
| triangles colliding (held out) | 25.8% | 38.3% | 22–7, p 0.008 |

The drawing keeps 96% of its numbers (45.3% against 47.2% on colliding clips) and follows the
collision in 99.7% of the frames where it matters. Gallery:
`logs/pictures/bounce-flow-collide-shapes-cond-sharp-step29999-g1-rollout-rollout-collide-sharp/`.

**Where the loss is now.** From the pixel reader's start, the exact simulator keeps 77.7% of
colliding clips and the learned dynamics 47.2%: **the dynamics costs 30 points, the reader 22**.
The reader is close to what one reading of three frames allows (the nudged simulator: 82% at a
0.25 px error before contact); the dynamics, at 55.9% even from the true state, is the lever.

### Weighting the loss toward collisions (built 2026-12-22, queued for the night of 12-23)

`dynamics-check` found that k10's learned motion is 0.36 px off by the frame before contact and
0.32 px/frame off along the line of centres after it, and that the exact simulator nudged by
0.25 px before contact already loses 18% of colliding clips. So a small error matters far more
near a collision than anywhere else, and the training loss does not know that: it is the mean
squared error over every shape in every predicted frame, and in most of them a shape is moving in
a straight line. The longer run at five sub-steps (`rollout-collide-long`) showed where extra
training goes under that loss: to the clips where nothing meets, while colliding clips got worse.

`contact_weight: 3.0` makes the entries that decide a clip count more:

```mermaid
flowchart LR
    S["the simulator's own events<br/>(which shapes, which frame)"] --> F["contact_frames: the frame<br/>before, of and after<br/>(walls left out)"]
    F --> W["weight 4x on those entries,<br/>1x on the rest"]
    P["learned motion's prediction"] --> E["squared error<br/>per shape and frame"]
    W --> L["weighted mean"]
    E --> L
```

* **An entry is one shape in one predicted frame.** The marked ones are the two shapes of each
  collision, in the frame before it, of it and after it: 37% of all entries. Marking every shape
  *near* another was tried first and rejected: within 24, 30 or 36 px it covers 49, 73 or 87% of
  the entries, which is most of the clip and so hardly a weighting at all.
* **Walls are not marked.** A wall does not amplify an error the way a contact between two round
  shapes does (nudged clips that only meet walls stay ~99% right).
* **It is a weighted mean**, so the loss keeps its scale and the same learning rate applies. With
  no weight the loss is the old one exactly, and a test holds an all-ones weight to it.
* The validation number is still the plain error in pixels, so it stays comparable with k10's.

`configs/rollout-collide-contactw.yaml` is k10's dynamics recipe (10 sub-steps, 60,000 steps) with
that one key, over `rollout-collide-sharp`'s reader, borrowed and not retrained. In `rollout-check`
the reader + exact column must therefore match `rollout-collide-sharp`'s 77.7%; if it does not,
something other than the loss changed.

**What would say it worked:** colliding clips from the true state above k10's 55.9%, the approach
error under 0.36 px, from the pixel reader above 47.2%, and the drawing above 45.3%. The risk is
the other direction: weight taken from straight motion could cost the clips where nothing
collides, so the seen row is read too. `logs/queue/contactw-1223.sh` trains it in the night
window (about 4 hours), then runs `rollout-check`, `dynamics-check` and
`flow-collide-shapes-cond-sharp` drawn from its numbers, paired against `rollout-collide-sharp`.
The Pictures tab's two rollout tables say in their caption when a run was trained this way.

#### Measured (night of 2026-12-23): it made the dynamics worse

Training took 2 h 09 min (0.13 s/step, the card to itself), 60,000 steps, none skipped; the kept
weights are the last. The plain validation error ended at 1.33 px (median worst centre over 5
frames), against k10's 1.21.

The check passed: with the same reader, reader + exact came out at 77.7% of colliding clips, as
for `rollout-collide-sharp`, so the loss is the only thing that changed. And everything moved the
wrong way:

| within 2 px in every judged frame | sharp (plain loss) | contactw (collisions 4x) |
|---|---|---|
| colliding, true start + learned dynamics | 55.9% | 51.9% |
| colliding, reader + learned dynamics | 47.2% | 44.4% (paired p 0.16) |
| colliding, drawn by cond-sharp | 45.3% | 40.6% (39–65, p 0.014) |
| seen, drawn | 63.4% | 59.8% (51–84, p 0.006) |
| apart, reader + learned | 93.2% | 89.8% |
| triangles colliding (held out), drawn | 38.3% | 35.0% (p 0.59) |
| purple triangles (held out), drawn | 57.5% | 57.5% |

`dynamics-check`, from the true state (k10's dynamics is the plain-loss one):

| | k10 | contactw |
|---|---|---|
| colliding, learned | 57.2% | 51.9% |
| colliding, learned then exact (the approach) | 69.7% | 65.8% |
| colliding, exact then learned (the collision and after) | 58.1% | 52.3% |
| approach error at the frame before contact, median | 0.36 px | 0.40 px |
| velocity error after a collision, along / across the normal | 0.32 / 0.18 px/frame | 0.47 / 0.21 |
| speed lost in a collision (signed median) | 0.13 px/frame | 0.25 |
| wall only, learned | 96.6% | 95.1% |

The collisions got worse too, which is the part that was weighted. After a collision it loses
twice the speed k10 does. So counting those frames more did not buy precision there; it made the
whole motion rougher, walls and straight runs included. Why is not measured. One reading that
fits: the weighted frames are also where the error is largest, so the weighting mostly turned up
the noise in the gradient, and the straight motion every collision starts from was trained less.

One run each, one seed. Two runs of different recipes have come within 0.1 point of each other
before (the contact rerun and k10: 55.8 and 55.9%), but the noise between two seeds of the same
recipe has never been measured, so a 4-point gap on the numbers is not certainly real. The drawing
difference is significant (p 0.014 on colliding clips, 0.006 on seen). Either way it did not help,
and `rollout-collide-sharp` (k10's dynamics) stays the one to use.

Three tries at the dynamics now: the free pair messages (k10), a contact-only rule, and this loss.
They give 55.9, 55.8 and 51.9% from the true state. A seed rerun of k10 would say how much of
any gap is noise before a fourth variant is tried.

#### How far apart are two seeds? (measured, night of 2026-12-24)

`configs/rollout-collide-k10-seed2.yaml` is `rollout-collide-sharp` exactly (k10's dynamics recipe
over the same borrowed pixel reader) with `seed: 2` in place of 1337. The seed sets the dynamics'
initial weights, its batches and the noise on its inputs; the train/validation split is by index
and does not move. A test pins the config to k10's with only the seed and the borrowed reader
changed. Against `rollout-collide-sharp`, reader + exact must again be 77.7%, and every other
difference is the spread between two runs of one recipe: the size a gap between two recipes has
to beat before it means anything. `logs/queue/seed-1224.sh` trains it (about 2 hours) and runs
the same checks and paired comparisons as the collision-weighted run.

**Measured: further apart than any recipe change so far.** It trained in 2 h 11 min (val median
1.19 px against 1.21). Reader + exact came out at 77.7% again, given-frame error 0.23 px, both
bit-identical, so only the dynamics changed. Within 2 px in every predicted frame, 547 colliding
clips, paired per clip (seed 2 only – seed 1337 only):

| colliding clips | seed 1337 (`rollout-collide-sharp`) | seed 2 | paired |
|---|---|---|---|
| truth + learned | 55.9% | **62.0%** | 66–33, p 0.001 |
| reader + learned | 47.2% | **51.2%** | 63–41, p 0.04 |
| drawn by cond-sharp | 45.3% | **46.8%** | 62–54, p 0.52 |
| seen, drawn (900) | 63.4% | 64.2% | 75–68, p 0.62 |
| dynamics-check, learned | 57.2% | 61.8% | |
| approach, px off before contact | 0.36 | 0.34 | |
| velocity error along / across the normal, px/frame | 0.32 / 0.18 | 0.36 / 0.18 | |

The two seeds differ by **6 points** on the dynamics' own number, and the paired test calls it
significant. That test asks whether *these two trained models* differ on *these clips*, and they
do. It does not ask whether the *recipes* differ, because it cannot see how much a recipe moves from
one training run to the next. Set beside the gaps measured earlier:

- **contact dynamics, 55.8% against 55.9%:** the tie stands, but "ties" now means only "inside a
  6-point spread". It is not evidence that the contact form is equal to the free one.
- **collision weighting, 51.9% against 55.9% (truth + learned) and 40.6% against 45.3% drawn
  (p 0.014):** both gaps are smaller than the distance between two seeds of the unweighted recipe
  (6.1 points, and seed 2 beats the weighted run 86–31 on the same clips). "Made it worse" was a
  claim about one run each. It is **not established**. Read it as "did not help by more than the
  seed noise".
- **The drawing barely moves** (45.3 against 46.8%) while the numbers move 4 points: the drawing's
  own sampling noise (§ bias or noise) is large next to this, so the drawn row is the weaker witness.

So a recipe comparison of these dynamics needs **several seeds on each side**, compared by the
spread of their means, before a gap of a few points means anything. Seed 2 is now the best
single dynamics (and cond-sharp draws 46.8% of colliding clips from its numbers, the best single
draw so far), but it is the same recipe: it is a luckier run, not a better method.

**Three seeds a recipe (queued for the nights from 2026-12-25).** `configs/rollout-collide-k10-seed3.yaml`
and `-seed4.yaml` give k10's recipe three more runs beside seeds 1337 and 2, and
`configs/rollout-collide-contactw-seed2.yaml` and `-seed3.yaml` give the collision-weighted recipe
three in all; each differs from its recipe's first run only in `seed` (a test pins it).
`logs/queue/seeds-1225.sh` trains two a night, each followed by the same rollout-check,
dynamics-check, drawing and paired compare against its recipe's seed-1337 run. The recipes are then
compared by their runs' means and spread, not by one clip-paired test.

## Traps to keep

1. **A score that borrows a name it does not earn.** There is no FID here: FID needs a
   pretrained Inception network. When G1+ need a distribution score, it will be a distance
   in the feature space of *our own* classifier, named as such (gotcha 12).
2. **Codebook collapse is silent.** Printed every logged step (`used a/b/c/d`) and in every
   report.
3. **`ImageCaptions(val_frac=0)` still keeps one picture back** (`max(1, …)`), so the first
   reader check said "7,999 of 7,999". The reader and the held-out scores read the whole set
   as one split (`split="val", val_frac=1.0`).
4. **A report started from the browser runs on the CPU**: a button must never put work on a
   card someone else is using. The night queue passes `--device cuda` itself.
5. **A learned judge is trusted only where it agrees with an exact one.** G4b's contrastive
   model is checked against the reader on pictures whose facts are known, originals and damaged,
   before its number is read on its own. Its score is `own_clip`: our feature space, not
   CLIPScore.
6. **A contrastive loss must know which pictures say the same thing.** With 60 or 270 facts, a
   batch repeats facts; CLIP's diagonal would count those as mismatches and train anyway
   (lesson 34).
7. **A video judge must read every frame, and must know which way is up.** One good frame says
   nothing about the other seven, and a picture's rows grow downwards, so "up" is a falling row
   index (lesson 37).

## The code, in reading order

| # | file | what to look for |
|---|---|---|
| 1 | [`pictures/reader.py`](../aksharallm/pictures/reader.py) → `read`, `judge` | foreground by distance from the background, blobs by flood fill, shape by bounding-box fill; why the reader must be exact on the originals |
| 2 | [`pictures/tokenizer.py`](../aksharallm/pictures/tokenizer.py) → `PictureConfig`, `PictureTokenizer` | the 2-D codec: encoder, `ResidualVQ` on the flattened grid, decoder; `encode`/`decode` and the codebook-prefix dial |
| 3 | [`audio/vq.py`](../aksharallm/audio/vq.py) → `ResidualVQ` | the quantizer, unchanged from audio: EMA, seeding, restart, dropout |
| 4 | [`pictures/train.py`](../aksharallm/pictures/train.py) → `main` | the trainer contract (pid, STOP, session records, resume with the data generator's state), codebook use every logged step |
| 5 | [`pictures/measure.py`](../aksharallm/pictures/measure.py) → `ladder`, `compare`, `gallery` | PSNR, the reader at each codebook count, codebook use, per-picture verdicts paired by a sign test |
| 6 | [`pictures/__main__.py`](../aksharallm/pictures/__main__.py) | `read`, `report`, `compare`, `reports` |
| 7 | [`pictures/codes.py`](../aksharallm/pictures/codes.py) → `WORDS`, `flatten`, `CodesDataset.rows` | G1's vocabulary of words and codes, position-major order, the loss on codes only, the `NULL` caption |
| 8 | [`pictures/gen.py`](../aksharallm/pictures/gen.py) → `sample`, `draw`, `PicGenTransformer` | the slot mask, classifier-free guidance over one shared KV cache, decoding through the tokenizer; the (row, column, codebook) slot embedding, taken from the cache's offset while decoding |
| 9 | [`pictures/train_gen.py`](../aksharallm/pictures/train_gen.py) → `main` | the same trainer contract; refuses codes from a different tokenizer; draws all 60 captions at each sample |
| 10 | [`pictures/score.py`](../aksharallm/pictures/score.py) → `report`, `compare` | seen vs held-out captions, copies of training pictures, variety, per-drawing verdicts paired |
| 11 | [`pictures/flow.py`](../aksharallm/pictures/flow.py) → `flow_loss`, `sample`, `FlowModel` | G2: the straight path and its velocity, Euler sampling with guidance, the transformer run bidirectionally over [time, words, patches] |
| 12 | [`pictures/train_flow.py`](../aksharallm/pictures/train_flow.py) → `evaluate`, `main` | the trainer contract again; val on fixed pictures, noise and times |
| 13 | [`pictures/latents.py`](../aksharallm/pictures/latents.py) → `picture_latent`, `encode_latents`, `decode_latent` | G3's corpus: the quantized latent, per-channel normalising from the training split, decoding with or without snapping |
| 14 | [`pictures/autoencoder.py`](../aksharallm/pictures/autoencoder.py) → `PictureAutoencoder` · [`train_ae.py`](../aksharallm/pictures/train_ae.py) | G3b's coder: the tokenizer's encoder and decoder around a Gaussian latent, the KL term, drawing from the mean; its trainer judges reconstructions with the reader |
| 15 | [`pictures/phrases.py`](../aksharallm/pictures/phrases.py) · [`pictures/text.py`](../aksharallm/pictures/text.py) | G4a: ten training phrasings and two held out, facts recovered only for the portal's free text; the frozen text model, zero padding and its cache |
| 16 | [`pictures/drawer.py`](../aksharallm/pictures/drawer.py) → `load_drawer` | one door for G1, G2 and G3: draw, score, copies through the tokenizer; `corpus_kind` picks 60 shapes or 270 scene facts |
| 17 | [`pictures/scenes.py`](../aksharallm/pictures/scenes.py) → `render`, `HELD_OUT` | G4b's second corpus: size and place in one column, two held-out combinations; the reader's `size_of` and `where_of` read them back |
| 18 | [`pictures/clip.py`](../aksharallm/pictures/clip.py) → `clip_loss`, `ClipModel`, `rank`, `agreement` · [`train_clip.py`](../aksharallm/pictures/train_clip.py) | G4b: every same-fact caption a match, padding masked out of the text head, a picture's closest caption among every caption its corpus can say, Cohen's kappa against the reader |
| 19 | [`pictures/coco.py`](../aksharallm/pictures/coco.py) → `pack`, `square` · [`pictures/photos.py`](../aksharallm/pictures/photos.py) → `score`, `frechet` | G4c: COCO packed from the archives in order with its captions; the photo report, every number beside the real photos' and chance, the Fréchet distance by two `eigh` calls |
| 20 | [`pictures/measure.py`](../aksharallm/pictures/measure.py) → `shrink` · [`pictures/clip.py`](../aksharallm/pictures/clip.py) → `picture_vectors` | larger photos: a 128-px drawing shrunk by the same area filter the 64-px corpus was packed with, before the 64-px judge sees it |
| 21 | [`pictures/adversarial.py`](../aksharallm/pictures/adversarial.py) → `PatchDiscriminator`, `d_loss`, `g_loss`, `adaptive_weight` · [`measure.py`](../aksharallm/pictures/measure.py) → `sharpness` · [`photos.py`](../aksharallm/pictures/photos.py) → `recon_report`, `through` | sharper photos: the discriminator beside the pixel loss, its late start and adaptive weight in `train_ae.py`, and the fine-detail measure that says whether it worked |
| 22 | [`pictures/video.py`](../aksharallm/pictures/video.py) → `render_clip`, `motion_of`, `judge_clip`, `encode_video_latents` · [`flow.py`](../aksharallm/pictures/flow.py) → `FlowModel.forward` (5-D input, `frame_emb`) | G5: the clip corpus as descriptions and seeds, the judge on every frame plus the centre's motion, every frame to the latent, and the flow model over eight frames in one sequence |
| 23 | [`pictures/bounce.py`](../aksharallm/pictures/bounce.py) → `trajectory`, `state_of`, `judge`, `baseline` · [`flow.py`](../aksharallm/pictures/flow.py) → `flow_loss`, `sample` (`context_frames`) | G5b: the physics and its one rule about the given frames, the judge against the simulator, the two baselines, and the given frames held clean, fixed and loss-free. G5c: `_collide_path` (sub-steps, the approach test, the impulse), `CONTACT`, `CLEAN`, `held_out`'s colliding triangles, the `walls only` guess, `follows`, and the collide-angle world (`VERTICAL_DEG`, `shape-v`, `collides_vertically`). Several draws: `pool` (the bias/spread identity), `several`, `draws_report` (`DRAW_SEED`) |
| 24 | [`flow.py`](../aksharallm/pictures/flow.py) → `state_loss`, `FlowModel.state_head`, `flow_loss(state=)`, `sample(states=)`, `noisy_cond`, `FlowModel.cond_tokens`, `read_head`, `align_reads` · [`bounce.py`](../aksharallm/pictures/bounce.py) → `clip_state`, `corpus_states`, `head_verdict` · [`train_flow.py`](../aksharallm/pictures/train_flow.py) → `state_batch`, `evaluate` | the state head: one shape-to-slot assignment per clip and the first n slots, the head's loss on the same forward pass, val kept to the velocity, the head read halfway along the path, and judged like a drawing. The second try: `state_t0` (the rows put at t = 0 in `flow_loss`, the only ones the state loss reads), the read at the sampler's first step, and `evaluate`'s two passes |
| 25 | [`rollout.py`](../aksharallm/pictures/rollout.py) → `ShapeReader`, `PixelReader`, `frame_input`, `fit_line`, `Dynamics`, `ContactDynamics`, `dynamics_loss` (its `weight`), `guarded_step`, `BestWeights`, `carry_forward`, `breakdown_clip` · [`train_rollout.py`](../aksharallm/pictures/train_rollout.py) · [`__main__.py`](../aksharallm/pictures/__main__.py) → `cmd_rollout_check`, `cmd_dynamics_check` · [`bounce.py`](../aksharallm/pictures/bounce.py) → `collide_states`, `contact_frames`, `corpus_contacts` | find, then carry forward: the per-patch reader (a logit and an offset, no two neighbours), the line fit across frames, the pair-message dynamics that starts straight and reports each frame's displacement, and the four-way decomposition; then where the dynamics loses: three rollouts per clip split at its first event, and the simulator restarted from its own velocity (not the frame's displacement); the trainer skips non-finite steps and saves its best-by-val weights, never NaN ones; the pixel reader (one output a pixel, offset taught at every pixel near a centre, colour left out) and `render_masks` in the trainer |
| 24 | [`portal/pictures.py`](../aksharallm/portal/pictures.py) · [`static/js/pictures.js`](../aksharallm/portal/static/js/pictures.js) | the Pictures tab: reports with the gallery inlined (paths re-checked to sit inside `logs/pictures/`), compare, inline Draw, jobs through `portal/jobs.py` |

Tests: `tests/test_pictures.py`. They cover the reader on every count × colour × shape, the
reader seeing blur and recolouring, the codebook prefix ignoring later codebooks, batch
independence in train mode, the ladder and the paired compare, the trainer's save and
resume, and the portal refusing a gallery path outside `logs/pictures/`. Six mutants were
checked red: loose shape thresholds, swapped compare columns, a missing containment check,
BatchNorm in place of GroupNorm, a resume restarting at step 0, and a prefix decode reading
every codebook. [Lesson 29](lessons/29-pictures.md) breaks the reader.

`tests/test_picgen.py` covers G1: the flatten order and its inverse, the loss on codes only and
the dropped caption, the slot mask, guidance (a constructed model that prefers one code with a
caption and another without, so `w = 0`, `1` and `3` must each pick the right one), the paired
comparison refusing different captions, the trainer's resume and its refusal of another
tokenizer's codes, and the portal's inline draw. Six mutants were checked red: guidance halves
swapped, guidance ignoring the unconditional half, the IMG marker left in the loss, codebook-major
flattening, the wrong slot range, and the tokenizer check removed.
The slot embedding adds three more: the slot names the right cell and codebook, cached decoding
matches the full forward (red if the offset is taken as 0, if the slot is off by one, or if row
and column are swapped), and a `pos2d` checkpoint round-trips.
[Lesson 30](lessons/30-guidance.md) breaks guidance.

`tests/test_flow.py` covers G2 with exact oracles: patches cut and put back in raster order; a
velocity field that knows the picture must be integrated onto it exactly; the true velocity
scores zero loss and its negative does not; guidance must combine a model that says +0.1 with
a caption and −0.1 without in the right proportions; patch 0 must change when only the last
patch does (bidirectional); val loss is repeatable; and the drawing door and the portal take a
G2 checkpoint. Six mutants were checked red: times one step late, the target's sign flipped,
guidance halves swapped, a causal transformer, stepping backwards, and patches out of order.
[Lesson 31](lessons/31-flow-matching.md) flips the velocity.

G3 adds three tests: latents normalised on the training split decode back to the tokenizer's own
`q` (float16 storage aside); an oracle that flows to a known normalised latent must produce the
decoder's picture of the *denormalised* latent (and a latent model without its tokenizer is
refused); and a G3 run carries its statistics into the checkpoint, draws through the door as
G3, and refuses latents written by a different tokenizer. Four mutants were checked red: no
denormalising, the latent clamped like pixels, no tokenizer check, statistics not saved.
[Lesson 32](lessons/32-latent.md) skips the denormalising.

G3b adds three: the autoencoder draws from its mean in eval mode and its KL is zero at the prior;
one loader opens either coder and G3's latents come from the autoencoder's mean (with nothing to
snap to); and a G3b run scores copies with the VQ tokenizer, not the autoencoder. Three mutants
were checked red: sampling in eval mode, ignoring the autoencoder's latent, and scoring with the
autoencoder.

G5 adds `tests/test_video.py` (14): the reader right on every one of the 180 facts × 3 seeds and
reading a clip played backwards as the opposite motion; a clip that stands still, loses a shape
for one frame or changes colour for one frame fails; paths stay in the frame and shapes never
touch; the corpus holds no held-out combination and training never uses the held-out phrasing;
the frame embedding separates a clip from its reverse (and without it the output is the reversed
output to within ~1e-4); a still model builds no frame embedding; the loss is zero for the true
velocity of a clip and the sampler returns clips; latents normalised with statistics of the
*training* clips (a corpus whose two splits differ, so the check can tell); the trainer end to
end, judging its drawings; and two reports paired clip by clip, refusing a different seed. Nine
mutants were checked red: "up" read as "down", a judge reading one frame, paths ignoring the
travel, the frame embedding dropped, the seed check removed, statistics over every clip, the
loss's time shaped for pictures only, the held-out phrasing used in training, and the corpus
kind not saying "videos". The bigger model's config is pinned to differ from the first only in the transformer's size. [Lesson 37](lessons/37-motion.md) turns the picture upside down.

G5b adds `tests/test_bounce.py` (18): a wall reflects a shape (the top wall is the low row) and
the other axis keeps its speed; the true clips score 100% and the baselines are right exactly
where they should be; a drawing that slides on through the wall, judged from its pixels, agrees
with the position-only baseline clip by clip and fails nearly every clip that bounces; the
corpus holds neither held-out group and never bounces between the given frames; the test set is
fixed; the given frames are held fixed while drawing and carry no loss; a model that draws every
frame builds no "given" embedding; reports pair only on the same clips; the config is the bigger
G5 model with given frames and nothing else; the portal lists and pairs bounce reports; the tolerance curve agrees with the verdict at 2 px and only loosens; and, for three given frames, the guess reads the last two given frames, a frame before the judged ones never counts, a given frame can never be judged, reports judged from different frames do not pair, a paired bouncing row counts bounces in the judged frames, and the three-frame config changes one key.
Eight mutants went red (top and bottom swapped, a judge that ignores positions, bounces allowed
between the given frames, a baseline a frame late, the given frames not held, a loss on them, the
embedding always built, the corpus keeping held-out clips, the compare not routed). One
survivor was an equivalent check and was removed. [Lesson 38](lessons/38-physics.md) makes the
judge look without measuring.

G5c adds eleven to `tests/test_bounce.py` (29): a head-on collision swaps the velocities and a
glancing one keeps momentum and energy (and passes straight through without `collide`); a pair
already separating inside contact distance does not collide again; no two shapes ever get close
enough to touch on screen; the collide test set is clean in its given frames, judged exactly, and
walls only is exact where the shapes stay apart and wrong where they meet; the collide corpus
holds no colliding triangle and still holds triangles; the collide config changes only its
data; and `follows` scores the true clips 1.0 and a clip whose shapes pass through each other 0.0
(two more mutants red: the comparison reversed, the 3 px gap filter dropped); a collision is
labelled by its angle of contact (vertical `shape-v`, horizontal `shape`, both still collisions);
the angle corpus holds no vertical collision while every shape collides; the angle world's physics
is the collide world's; and the two follow-up configs change one thing each (three more mutants
red: the angle test reversed, a vertical contact not counted as a collision, vertical collisions
not held out); and the simulator from pixels beats walls only where shapes meet, is nearly
perfect where they do not, and reads triangles once their centroid offset is undone (three more
mutants red: collisions off, the offset dropped, a two-frame speed in place of the fit). Seven mutants went red (the impulse's sign, contact too close, two clean frames, colliding
triangles not held out, walls only falling back to straight on, collisions ignored when a clip is
rendered, and the approach test removed, which survived the first five tests and is what the
separating-pair test was written for). [Lesson 39](lessons/39-collisions.md) removes it.

Several draws add four (`tests/test_bounce.py`, 34): one draw² is bias² + spread² and the
consensus is the draws' average; two draws 3 px either side of the physics each fail while their
consensus passes with all of the miss spread, two draws 3 px off the same way stay off with none
of it spread, and one right draw makes best-of right; draw 0 uses the report's own seed, so its
report is the ordinary one and pairs with the consensus; and the portal lists a consensus report
and passes the draws to the job (refusing 17). Seven mutants red: the consensus taken from draw 0,
spread measured against the truth, draw 0 seeded off by one, best-of as all-of, the average not
re-ordered onto the truth (it survived until draw 0 was not in the truth's order), the draws not
passed to the job, the range check dropped.

The state head adds seven (`tests/test_bounce.py`, 41): the run changes one key; a weight-0 model
has no head and loads an earlier checkpoint strictly; the state loss ignores shape order, refuses
a real shape read from an empty slot and refuses slots that swap shapes halfway; the simulated
state is the physics (velocity the displacement, frame 1 taking frame 2's); the head's weighted
loss is added, reaches the shared transformer, and validation ignores it; the truth as the head's
reading passes, 3 px off in a judged frame fails and 9 px off in a given frame does not, and its
verdicts pair against the drawings; the sampler reads the head halfway, from the captioned half
under guidance, without changing the drawing. Twelve mutants red, two of them only after the tests
were tightened: the empty-slot rule (its first test never built the case where a real slot matches
"no shape") and the guidance half (the first test checked shapes, not which half was read).

The second try adds three (44): the run changes exactly `state_weight` and `state_t0`; the state
loss's rows are at t = 0, their inputs do not change when the answer does (the other rows' do),
and only their readings enter the loss; a `state_t0` model is read at the sampler's first step and
its validation equals the velocity-only number. Six mutants red (no t = 0 rows, the loss over
every row, the t = 0 rows put at the end, the read moved back halfway, the head's validation pass
sharing the velocity's noise, the velocity total taken after the head's pass), checked with the
bytecode cache off: a mutant restored in the same second at the same size left a stale `.pyc`
that made the clean code fail once. Drawing from the numbers adds four (48): the run changes only `state_cond`; the state
tokens are a set, reach the velocity, and an empty slot carries nothing; the head's t = 0 rows
are handed empty tokens and the rest the noisy state (validation: the exact state); the sampler
reads the head once at t = 0 with empty tokens and conditions every step on its first `count`
slots, or on a given truth. Seven mutants red. One more (49) after the first launch died at the
run's final validation: every `evaluate` call in `train_flow.main` must be handed the states.
Averaging the head's readings adds three (52): readings are matched slot by slot before they
are averaged, and never with an empty slot; reading 0 uses the drawing's own noise and the rest
the same given frames with fresh noise, and a state_cond model draws from the average; a head
that only watches is averaged without changing the drawing. Five mutants red.
Find, then carry forward adds `tests/test_rollout.py` (9): the reader's targets mark each shape's patch and an absent slot neither marks nor unmarks one; it takes the strongest patches but never two neighbours; a line fit through three readings in any order; untrained dynamics move straight, treat shapes as a set, and an absent shape neither moves nor pushes; the dynamics loss is zero for straight motion and ignores empty slots; the state handed to the drawing holds displacements; a rollout report draws from exactly those numbers (with an empty slot, which the first version of the test never built); sub-steps still start straight and report each frame's displacement; and when another model draws, the numbers are still made over the reader's own model. `dynamics-check` adds five: the simulator restarted from its own velocity continues the clip (and a frame's displacement is not that velocity); with the exact physics as the dynamics every arm is perfect and the turn is whole; a dynamics that ignores collisions is blamed for the collision, not the approach; collisions in one frame stay pairs; and the portal starts a check only for a real rollout. `ContactDynamics` adds six: untrained it moves straight; two shapes in contact exchange along the line and keep their momentum; shapes far apart do not touch; it treats shapes as a set and an absent one does nothing; a saved one loads as one; and the contact run is k10 with one key changed (six mutants red). The collision-weighted loss adds five: the marks cover the frames around a collision and not a wall; all-ones weights give exactly the plain loss; a weighted entry counts more, in a weighted mean; the run is k10 with a weighted loss and the pixel reader; and a borrowed reader must be the kind, and have read the model, the config names (mutants red). Lesson 42 breaks the no-neighbours rule.

G4b adds `tests/test_clip.py` (13): the reader on every scene and on a wrong size and place,
a corpus that never draws its held-out combinations, scene captions round-tripping while shapes
phrasings stay G4a's, a scene report broken out by attribute and held-out combination, CLIP's
loss exactly at one match per row, two pictures of one fact never pushed apart, padding never
changing an embedding, rank, agreement and kappa, the none-fits floor (below it nothing fits,
the closed verdict kept; a quantile of clean originals; one checkpoint's floor never another's),
and the trainer's save and resume. Sixteen mutants were checked red. G4c adds
`tests/test_coco.py` (7): photos packed in order with their own captions, a photo's five
captions as one match, a padded batch encoding each caption exactly as alone (and the cache
bounded), the Fréchet distance against its closed form, the photo report's ceiling and floor,
the flow trainer reading one of a photo's own captions, and the photo autoencoder's PSNR-only
report. Eight mutants were checked red. Sharper photos add `tests/test_sharper.py` (11): sharpness
is 1 for the same photos, far below 1 for a blur, and ordered; the hinge losses point the right
way; one decoder step on the adversarial loss raises the discriminator's score on its patches;
the adaptive weight matches the two gradients and cancels a louder adversary; with the adversary
off nothing about a run changes; it starts on its step and best is chosen after it; a resume
carries the discriminator on and refuses to restart it; two reconstruction reports pair photo by
photo; both new configs are one change from their controls; the portal lists reconstruction
reports. Ten mutants were checked red (one, the rule for best, only after a test was added for
it; and the decoder-step check first passed with its sign flipped, on a flat test picture where
GroupNorm had no variance to work with). Larger photos add four to `tests/test_coco.py`: a
photo packed large and shrunk is the photo packed small, the judge shrinks larger photos to its
own size, the 128-px runs keep the 64-px runs' compression and sequence length (it caught the
first config, whose 16×16×8 latent compressed twice as hard), and a report reads the val photos
of the size its model trained on. Four mutants were checked red.

G4a adds five: every phrasing says its facts and the held-out phrasings are never drawn for
training; a text model reads vectors and its empty caption is zeros; the text encoder pads with
zeros, truncates and caches; sentences are judged against their facts, not parsed; and two
phrasings pair by fact but refuse to pair by accident. Four mutants were checked red: held-out
phrasings in training, a NULL id for the empty caption, captions parsed instead of facts, and
the padding filled. [Lesson 33](lessons/33-held-out-phrasing.md) leaks the held-out phrasings.
