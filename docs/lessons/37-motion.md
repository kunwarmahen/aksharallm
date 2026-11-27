---
id: motion
title: Moving pictures, and which way is up
doc: docs/26-pictures.md
files:
  - aksharallm/pictures/video.py
  - aksharallm/pictures/flow.py
  - aksharallm/pictures/reader.py
verify: tests/test_video.py::test_the_reader_reads_every_original_clip_right_and_motion_the_right_way_up
prereqs: [pictures]
minutes: 20
summary: G5 draws eight frames at once, and a clip says "two red circles moving up" only if every frame shows two red circles and they moved up. The judge reads motion from the centre of the shapes, first frame against last. A picture's rows grow downwards, so moving up is a falling row number. Get that backwards and every model is blamed for the judge's mistake.
---

# 37. Moving pictures, and which way is up

G5 ([doc 26](docs/26-pictures.md) § G5) is the still-picture flow model drawing **eight frames
at once**: 512 tokens, one bidirectional sequence across space and time, with a frame embedding
so each patch knows which frame it is in. The captions add a motion: "two red circles moving
left", "three green squares moving up". Two combinations never appear in training: purple
triangles, and **circles moving up**.

Every drawn clip is judged by rule, in `pictures/video.py`:

* `read` (the still-picture reader) on **every** frame: count, colour and shape must be right in
  all eight, so a clip that flickers or loses a shape for one frame fails;
* `motion_of`: the centre of all the shapes' pixels in the first frame against the last. The
  larger of the two displacements gives the direction, and it must be at least `MIN_TRAVEL`
  pixels, half of what the corpus moves them, or the clip is "still".

## Which way is up?

An image array is indexed `[row, column]`, and row 0 is the **top**. A shape moving up has a
falling row number, so `dy` (last centre minus first) is **negative**. `motion_of` therefore
says `"down" if dy > 0 else "up"`. Read it the way a graph is drawn, with y growing upwards,
and every clip moving up reads as moving down. Nothing crashes. The model trains on clips the
renderer made correctly and draws them correctly, and the judge then marks a quarter of its
clips wrong. In the circles-moving-up group that is every clip, so the one result G5 exists to
measure reads 0%.

The check is the judge's positive control: every fact the corpus can say, rendered from three
seeds, must be judged right, and a clip moving left, played backwards, must read as moving right.

---

## Exercise: turn the picture upside down

1. Run the check. Green.
2. In `aksharallm/pictures/video.py`, inside `motion_of`, change
   `return "down" if dy > 0 else "up"` to `return "up" if dy > 0 else "down"`.
3. Run the check. **It should fail**, on the first clip that moves up or down.
4. Put it back. Green.

> **What you just saw.** A judge is code, and its bugs read as the model's. That is why every
> judge in the picture line has a positive control: the reader on the originals must be right
> on every one before a single drawing is scored. The renderer and the judge use the same
> convention here (rows grow downwards) only because a test makes them agree.

## Run it yourself

```bash
python -m aksharallm.pictures video-read                     # the judge on originals: 100%
python -m aksharallm.pictures video-draw flow-video-shapes "two red circles moving up"
python -m aksharallm.pictures video-report flow-video-shapes --guidance 1
```

Or open the **Pictures** tab: "Moving pictures (G5)".

## What the judge then showed

With the judge trusted, it could answer a question about the *model*. The first run (14.6M
parameters, 30,000 steps) got motion right in 98–100% of clips but miscounted: 86% of seen clips
right, three shapes only 79%. Two runs then asked why, each one config key-group away from it
(tests pin both):

| run | what changed | seen clips | circles moving up | three shapes |
|---|---|---|---|---|
| `flow-video-shapes` | — | 86.2% | 86.7% | 78.8% |
| `flow-video-shapes-long` | 63,000 steps (the bigger run's GPU time) | 90.8% | 80.8% | 84.2% |
| `flow-video-shapes-big` | 512 wide × 12 layers (39.3M) | **94.7%** | **97.5%** | **91.7%** |

Same GPU hours, two ways to spend them: as steps they buy half the gain on captions the model
trained on and nothing on the combination it never saw; as width and depth they win every row,
paired clip by clip (doc 26 § "A bigger model for counting"). Compare any two reports yourself:

```bash
scripts/audio.sh flow-video-shapes-big                      # ~2.8 h on the card
python -m aksharallm.pictures video-report flow-video-shapes-big --k 8 --guidance 1 --device cuda
python -m aksharallm.pictures video-compare A.json B.json   # same captions, clips and seeds
```
