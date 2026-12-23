---
id: state-head
title: One shape per slot, for the whole clip
doc: docs/26-pictures.md
files:
  - aksharallm/pictures/flow.py
  - aksharallm/pictures/bounce.py
verify: tests/test_bounce.py::test_the_state_loss_ignores_shape_order_and_reads_the_first_n_slots
prereqs: [bias-or-noise]
minutes: 15
summary: The state head regresses every shape's centre and velocity beside the picture. Shapes have no order, so the loss tries every assignment of shapes to slots and keeps the best, once for the whole clip. Let it pick a fresh assignment per frame and a slot can swap shapes mid-collision while the loss stays at zero.
---

# 41. One shape per slot, for the whole clip

The collision model draws shapes that turn the right way but land 1–2 px off
([lesson 39](docs/lessons/39-collisions.md)). The physics from the same pixels keeps 75% of colliding clips
within 2 px; every model keeps 3–7%. One way to pose the problem differently
([doc 26](docs/26-pictures.md) § A state head): ask the model to say the physics as **numbers**,
not only as pixels.

`flow.state_weight` builds a small head (`FlowModel.state_head` in `pictures/flow.py`). It
averages each frame's hidden states and reads out three slots of four numbers: a shape's centre
(row, column) and its velocity. The simulator supplies the answer (`clip_state` in
`pictures/bounce.py`). The loss is added to the velocity loss on the same forward pass, so the
transformer that draws is the one that has to carry the numbers.

## The two rules in `state_loss`

Shapes come in no particular order, so slot 0 may hold any of them. `state_loss` tries every
assignment of the true shapes to the slots (six for three slots) and keeps the cheapest. Two
rules make that honest:

* **One assignment per clip, not per frame.** A slot must follow one shape through all eight
  frames. If each frame could pick its own assignment, two shapes that meet could swap slots at
  the collision. The head would then never have to know which way each one went, which is the
  whole question.
* **A clip of n shapes is read from the first n slots.** An assignment that leaves a real slot
  matched to "no shape" is not allowed, so whoever reads the head (the report) knows which
  slots to believe.

---

## Exercise: let the slots swap

1. Run the check. Green.
2. In `aksharallm/pictures/flow.py`, inside `state_loss`, change the per-clip error
   `err = ((pred.float() - tp.float()) ** 2).sum(-1).sum(1)` to
   `err = ((pred.float() - tp.float()) ** 2).sum(-1).min(1).values * pred.shape[1]`
   (each slot now takes the frame where it fits best: assignments chosen frame by frame).
3. Run the check. **It should fail**: a head whose slots swap shapes halfway now looks right.
4. Put it back. Green.

> **What you just saw.** The loss would still fall, and the head would still read out
> plausible numbers in every frame. It would just never have to know which shape is which
> after they meet, and that is exactly what the collision model gets wrong.

## Run it yourself

```bash
scripts/audio.sh flow-collide-shapes-state      # flow-collide-shapes + state_weight 1.0
python -m aksharallm.pictures bounce-report flow-collide-shapes-state --device cuda
python -m aksharallm.pictures bounce-compare <flow-collide-shapes report> <this report>
python -m aksharallm.pictures bounce-compare <this report> <this report> --b-head
```

The report gains a **state head** column: the head's own numbers, read halfway along the drawing
path and judged like a drawing. The last command pairs the model's drawings against its own head.
If the head is right and the drawings are not, the model knows the physics and the drawing loses
it. In the **Pictures** tab the column appears on any report from a state-head model.

Measured (2026-12-05): the first run failed, and the reason is a second lesson in the same family.
The head reached 0.65 px on validation and scored 0.3% in the report, because it had learned to
*read* the shapes off the half-noised predicted frames (85% right at t = 0.5, 2% at t = 0, where
those frames are pure noise) instead of predicting them. A loss that can be met by reading the
answer from the input will be met that way. See [doc 26](docs/26-pictures.md) § A state head.
The second try (`flow-collide-shapes-state0`) trains the head only on the quarter of each batch
whose predicted frames are pure noise, and reads it at the sampler's first step. It worked
(2026-12-06): drawings 30.3 → 39.2% seen and 3.3 → 10.1% colliding, and on colliding clips the
head's own numbers (16.6%) beat its drawings. Closing the leak is what turned the same head from
harmful into useful. The next run (`flow-collide-shapes-cond`) feeds the head's numbers back
as tokens the drawing is made from, and keeps them empty on the head's own rows for the same
reason: a head handed its answer copies it. Measured (2026-12-07): the drawings now track the
head (colliding 12.1% drawn, 13.7% from its numbers) and, given the true numbers, reach 66.4%;
the head itself is what is left to improve. Averaging eight readings of it changes nothing
(`--head-reads 8`): trained at t = 0, it ignores the noise, so its error is bias, not noise.
The fix was to stop asking an average of the patches where a shape is: a per-patch reader
finds the shapes in the given frames (0.31 px against the head's ~1.5) and a small learned
dynamics carries them forward; drawn from those numbers, colliding clips go 12.1 → 19.0%.
And the 66.4% from true numbers was the training noise's doing: retrained with 0.3 px of noise
on its tokens instead of 1.5 (`flow-collide-shapes-cond-sharp`), the same drawing draws 100% of
colliding clips within 2 px from true numbers, and from the learned numbers 36.0% against
their own 39.1% (cond: 22.5%). Noise on an input teaches a model how far to trust it.
[Lesson 42](docs/lessons/42-find-then-carry.md) carries the story on: a reader of the given frames' pixels
lifts the drawing to 45.3%, and the learned dynamics is what is left to fix.
