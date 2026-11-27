---
id: physics
title: A bounce you can see but not measure
doc: docs/26-pictures.md
files:
  - aksharallm/pictures/bounce.py
  - aksharallm/pictures/flow.py
  - aksharallm/pictures/reader.py
verify: tests/test_bounce.py::test_a_drawing_that_ignores_the_bounce_fails_where_it_bounces_and_only_there
prereqs: [motion]
minutes: 20
summary: G5b gives the model two frames and asks for six more of bouncing shapes. The judge checks every drawn shape against where the simulator put it, to within two pixels. Take the positions out of the judge and a model that slides straight through the walls scores as well as the physics, because every one of its frames still shows the right shapes.
---

# 38. A bounce you can see but not measure

G5b ([doc 26](docs/26-pictures.md) § G5b) is a prediction, not a drawing from a sentence. The
model is shown the first two frames of a clip of bouncing shapes and draws the next six. Every
shape moves in a straight line at its own speed and reflects off the walls, and two frames say
where each one is and how fast it is going, so the rest is decided.

`judge` in `pictures/bounce.py` asks two things of each predicted frame:

* **does it look right**: the still-picture reader reads the right count, colour and shape;
* **is it in the right place**: every drawn shape's centre is within `TOL` (2 pixels) of the true
  clip's, matching drawn shapes to true ones the best way round (`position_error`).

A clip is right only if both hold in all six frames: `"all": all(per) and worst <= TOL`.

## Why both

A shape that never learned the bounce keeps going the way frames one and two show, into the
wall and out of the picture, or along it. Every frame it draws is still "two red circles": the
right number, the right colour, the right shape. The reader cannot tell a ball that bounced from
one that did not, because it reads a still picture. The physics is in *where* the shapes are,
and only the position check reads that.

The check builds exactly that model, `straight on`, as pixels: frames one and two true, then
each shape carried on at its velocity, never reflected. Judged from those pixels, it must agree
clip by clip with the position-only `straight on` baseline: right on every clip with no bounce
in the predicted frames, wrong on nearly every clip with one.

---

## Exercise: let the judge only look

1. Run the check. Green.
2. In `aksharallm/pictures/bounce.py`, inside `judge`, change
   `"all": all(per) and worst <= TOL,` to `"all": all(per),`.
3. Run the check. **It should fail**: the shapes that slid through the walls now pass.
4. Put it back. Green.

> **What you just saw.** A judge that only looks would report a model that knows no physics as
> perfect, on 91% of clips that bounce. Video models are often scored that way (does each frame
> look like a plausible picture?), and that is why this corpus is synthetic: we wrote the
> physics, so the judge can hold every frame to it.

## Run it yourself

```bash
python -m aksharallm.pictures bounce-read --through ae-shapes   # the judge + both baselines
python -m aksharallm.pictures bounce-report flow-bounce-shapes  # the model, against them
```

Or open the **Pictures** tab: "Bouncing shapes (G5b)".
