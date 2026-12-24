---
id: find-then-carry
title: Find the shapes before you predict them
doc: docs/26-pictures.md
files:
  - aksharallm/pictures/rollout.py
  - aksharallm/pictures/bounce.py
verify: tests/test_rollout.py::test_the_reader_takes_the_strongest_patches_but_never_two_neighbours
prereqs: [state-head]
minutes: 15
summary: The state head averaged every patch of a frame, so it had already lost where each shape was, and it misread even the clean given frames by 1.5 px. A per-patch reader keeps the position. It takes the strongest patches, but never two neighbours, because one shape lights up the patches around it too. Let it take neighbours and one shape is counted twice while another goes missing.
---

# 42. Find the shapes before you predict them

The state head ([lesson 41](docs/lessons/41-state-head.md)) reads out each shape's centre and
velocity. Even on the three **given** frames, which are clean and in front of it, it was off by
1.3–1.6 px. Averaging more readings changed nothing, so the error was bias, not noise. The
cause is in how it reads: it averages a frame's 64 patch states first. An average has already
thrown away *which* patch a shape is in, and that is exactly the thing it is asked for.

So the numbers are now made in two steps, each measured on its own
([doc 26](docs/26-pictures.md) § Find, then carry forward):

1. **Find.** `ShapeReader` in `pictures/rollout.py` looks at every patch of a given frame and
   gives two answers: a logit for "a shape's centre is in this patch", and the offset of that
   centre inside the patch. On the given frames it is off by **0.31 px**.
2. **Carry forward.** A straight line through the three readings gives each shape's velocity
   (`fit_line`). A small network then moves the shapes on (`Dynamics`): it sends a message for
   every pair of shapes and takes five steps per frame. Its last layer starts at zero, so before
   training it moves everything in a straight line.

## The rule in `read`

A frame with `count` shapes needs `count` patches. The obvious choice is the `count` strongest
logits. But a shape near a patch edge lights up the patch next door as well, so the two
strongest logits can both belong to **one** shape. `read` walks the patches strongest first
and skips any patch that touches one already taken (Chebyshev distance 1, diagonals included).
The shapes in this world never come that close, because they bounce off each other first, so
the rule throws away nothing real.

---

## Exercise: let it take neighbours

1. Run the check. Green.
2. In `aksharallm/pictures/rollout.py`, inside `ShapeReader.read`, change
   `max(abs(r - rr), abs(c - cc)) > 1` to `max(abs(r - rr), abs(c - cc)) > 0`
   (now only the very same patch is refused).
3. Run the check. **It should fail.** Patches 9 and 10 sit side by side and both fire for one
   shape. The reader now returns both of them and never reaches patch 27, where the second
   shape is.
4. Put it back. Green.

> **What you just saw.** The reader still returns the right *number* of centres. Each one is
> a real, strong detection, and the loss it was trained on never asked about this case. Its
> numbers would just describe one shape twice. The learned motion would then carry that ghost
> forward, and the drawing would draw it.

## Run it yourself

```bash
python -m aksharallm.pictures.train_rollout configs/rollout-collide-sub.yaml
python -m aksharallm.pictures rollout-check rollout-collide-sub
python -m aksharallm.pictures bounce-report flow-collide-shapes-cond --state-from rollout --rollout rollout-collide-sub
```

`rollout-check` takes the problem apart. It crosses a start (the true state, or the reader's)
with a way to move forward (the exact simulator, or the learned motion) and judges only the
numbers. In the **Pictures** tab it is the "Find, then carry forward (G5c)" table.

Measured (2026-12-07), colliding clips within 2 px in every predicted frame, from the numbers
alone:

* reader + exact simulator 64.0%
* true start + learned motion 55.2%
* both learned 36.6%
* the state head 12.4%

Drawn from the reader-and-learned-motion numbers, colliding clips go 12.1 → **19.0%** and seen
clips reach 45.2%. The drawing still loses about half of what its numbers carry. With ten
sub-steps a frame (`rollout-collide-k10`) the numbers reach 39.1% and the drawings 22.5%.
The half that was lost was the drawing's training, not its ability: retrained with less
noise on its numbers (`flow-collide-shapes-cond-sharp`), it draws 100% of colliding clips
within 2 px from true numbers, and from k10's numbers 36.0% of colliding clips against the
numbers' 39.1%, so better numbers are now the whole game. `dynamics-check` shows why they
are hard: a collision turns a quarter-pixel error into a missed clip (the exact simulator,
nudged 0.25 px before contact, keeps 82%), and both the reader (0.31 px) and the learned
approach (0.36 px) are at that scale. A dynamics allowed to act only at contact
(`dynamics_kind: contact`) was level with k10 until it diverged at step ~13,500 on its first
run (2026-12-11). Bounded, and with the trainer skipping non-finite steps and keeping its
best weights, the second run (12-12) trained cleanly and tied k10 (55.8% of colliding clips
from the true state against 55.9%); its approach error was larger, near walls too, so telling
the network the shape of the rule did not make its numbers more precise. The reader's 0.31 px
is not its own either: it reads states made from the autoencoder's latent, which alone moves a
centre ~0.3 px, so `reader_kind: pixels` reads the given frames themselves (blob centres there
are 0.12 px off) with a small CNN, keeping k10's dynamics. It worked (night of 2026-12-13):
from its numbers the exact simulator keeps 77.7% of colliding clips (64.0% before), the learned
ones 47.2% (39.1%), and the drawing 45.3% (36.0%), so the dynamics is now the larger loss.
Its training error averages over every shape in every frame, most of them moving straight, so
`contact_weight` counts the frames around each collision four times
(`rollout-collide-contactw`). It made things worse (night of 2026-12-23): 51.9% of colliding
clips from the true state against 55.9%, and the drawing 40.6% against 45.3%, so where a loss
puts its weight is not the same as where a model gets better. How big a gap has to be to
mean anything was the next question, and the answer is "bigger than that": the same recipe with seed 2
(2026-12-24) reaches 62.0% from the true state against 55.9%, so a single run of each recipe cannot
settle a 4-point gap; three seeds of each are being trained to settle it. The hidden-state reader stays
tied to the model it was trained beside; `bounce-report --state-from rollout` makes the
numbers there and hands them to whichever model draws.
