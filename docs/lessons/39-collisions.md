---
id: collisions
title: Two balls that stick together
doc: docs/26-pictures.md
files:
  - aksharallm/pictures/bounce.py
verify: tests/test_bounce.py::test_a_pair_already_separating_inside_contact_distance_does_not_collide_again
prereqs: [physics]
minutes: 15
summary: G5c lets the bouncing shapes hit each other. The simulator moves in small sub-steps and makes two shapes collide when they are closer than a contact distance. Drop the one condition that they must also be approaching, and a pair that has just bounced, still inside that distance, swaps back, and swaps back again, and sticks.
---

# 39. Two balls that stick together

G5c ([doc 26](docs/26-pictures.md) § G5c) is G5b's box of bouncing shapes with one more rule:
two shapes that meet bounce off each other like equal billiard balls. `_collide_path` in
`pictures/bounce.py` moves every shape in `SUBSTEPS` small steps a frame, and after each one asks
every pair two questions:

* **are they touching**: closer than `CONTACT` between centres;
* **are they approaching**: `(v[i] - v[j]) @ d < 0`, where `d` points from one centre to the
  other. Negative means the gap is shrinking.

Only when both hold do the two swap the part of their velocity along the line between them:
`v[i], v[j] = v[i] - k * u, v[j] + k * u`.

## Why the second question

A collision is found a little late: by the sub-step that sees it, the two are already slightly
inside `CONTACT`. The swap turns them round, and a sub-step later they are moving apart, but
still inside `CONTACT`. Without the approach test, "touching" is still true, so they swap again,
back towards each other, and again, and the pair rattles in place or travels together. Nothing
crashes and the clip still renders; the physics is just wrong, and every model trained on it
would learn the wrong physics.

The check places two shapes just inside contact distance, already moving apart, and requires
that nothing happens: no collision event, and both keep their velocities.

---

## Exercise: forget to ask

1. Run the check. Green.
2. In `aksharallm/pictures/bounce.py`, inside `_collide_path`, change
   `if dist < CONTACT and float((v[i] - v[j]) @ d) < 0:` to `if dist < CONTACT:`.
3. Run the check. **It should fail**: the separating pair collides.
4. Put it back. Green.

> **What you just saw.** This bug survived the first five collision tests: a head-on
> collision still ends with the two moving apart, momentum and energy are still kept, and no
> shapes touch on screen. It took a test aimed at the one state where the condition matters, a
> pair that has just collided. Physics engines use exactly this guard, and a simulator that is
> your judge has to be right before any model is measured against it.

## Run it yourself

```bash
python -m aksharallm.pictures bounce-read --world collide          # the judge + three baselines
python -m aksharallm.pictures bounce-report flow-collide-shapes    # the model, against them
```

Or open the **Pictures** tab: "Bouncing shapes (G5b) and collisions (G5c)", world *collide*.

What the measurements later showed (docs/26 § G5c): a model trained on this simulator turns the
shapes the right way after a collision in 94–98% of frames, and after a collision at an angle it
never saw in 91%, but reads the outgoing speed 1–2 px a frame wrong, so the approach test you just
broke is part of a world the model has learned the shape of, not yet the numbers. Twice the
steps, twice the model and four times the clips all leave it there (3–7% of colliding clips within
2 px), while the same simulator started from the same pixels keeps 75%.
