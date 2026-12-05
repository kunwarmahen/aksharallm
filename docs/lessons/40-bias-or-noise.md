---
id: bias-or-noise
title: Ask the model twice
doc: docs/26-pictures.md
files:
  - aksharallm/pictures/bounce.py
verify: tests/test_bounce.py::test_draws_scattered_around_the_physics_agree_on_it_and_draws_wrong_together_do_not
prereqs: [collisions]
minutes: 15
summary: A flow model draws a sample, not an answer, so a miss can be the sampler's noise or the model's belief. Drawing each clip several times splits one from the other exactly. Take the "consensus" from the first draw instead of the average, and draws scattered evenly around the right answer look just as wrong as one draw.
---

# 40. Ask the model twice

The collision model of [lesson 39](docs/lessons/39-collisions.md) misses the outgoing speed by 1–2 px a
frame. Before changing how the problem is posed, there is a cheaper question
([doc 26](docs/26-pictures.md) § Bias or noise): **is the model wrong, or only unlucky?**

A flow model starts each drawing from random noise. Draw the same clip with another seed and the
shapes land somewhere else. So `bounce-report --draws 8` draws every clip eight times, reads each
shape's centre in every draw, and for each frame compares three things:

* **one draw** against the physics: the error you normally see;
* the **average** of the draws against the physics: **bias**, what the model believes;
* each draw against the average: **spread**, the sampler's noise.

`pool` in `pictures/bounce.py` computes them, and they are tied by an identity, not an estimate:
one draw² = bias² + spread². If spread is most of it, averaging draws fixes the miss. If bias is
most of it, no sampler setting can.

## The two halves the check builds

The check fakes two models from the true clips. One draws every shape 3 px to the right in one
draw and 3 px to the left in the other: each draw fails (3 > 2 px), their average is exact, and
all of the miss is spread. The other draws both 3 px to the right: the average is still 3 px off,
and none of the miss is spread.

---

## Exercise: average nothing

1. Run the check. Green.
2. In `aksharallm/pictures/bounce.py`, inside `pool`, change `mean = A.mean(0)` to
   `mean = A[0]` (the "consensus" is now just the first draw).
3. Run the check. **It should fail**: draws scattered around the physics now fail like one draw.
4. Put it back. Green.

> **What you just saw.** Nothing else looked wrong: the report still printed a consensus row
> and a noise table. But a consensus that is one draw cannot tell noise from belief, which is
> the only question the report exists to answer. Averaging is the whole measurement.

## Run it yourself

```bash
python -m aksharallm.pictures bounce-report flow-collide-shapes --draws 8 --device cuda
python -m aksharallm.pictures bounce-compare <its -draws8-first.json> <its -draws8.json>
```

On the CPU one draw of the 1,140 test clips takes about four hours, so this is a job for the card.
In the **Pictures** tab, set **Draws per clip** before Make a bounce report; a consensus report
shows the bias / spread table under its main one.

Measured on the card (2026-12-04): averaging eight draws took the 60k-step model's colliding clips
within 2 px from 6.9% to 15.2% (54–9), and the spread share was about 0.41: roughly 60% of one
draw's error is belief, 40% noise, while 25 or 200 Euler steps and guidance 2 changed nothing.
