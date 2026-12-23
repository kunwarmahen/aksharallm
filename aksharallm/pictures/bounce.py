"""G5b: bouncing shapes. Physics, predicted from two frames and judged against the simulator.

G5 drew a clip from its caption alone: "two red circles moving left" says everything about the
clip that matters, so the model only had to draw what the sentence named. A bouncing shape
is different. Where it is in frame five depends on where it started, how fast it was going and
which walls it met on the way, and none of that is in a sentence. So G5b asks the question a
world model asks (`world/` asks it on a grid, docs/25): **given the first two frames, draw the
next six.** The first frame says where every shape is, the second how fast and which way it is
going, and the rest is physics: straight lines at constant speed, reflected off the walls.

**The corpus** (`bounce_corpus`) is G5's clip corpus with one new kind of motion, `bounce`.
Every shape has its own velocity (each component 2.5–5.5 pixels a frame, either sign), moves in
a straight line, and reflects off the four walls like a ball off a cushion (`trajectory`). Two
shapes never meet: a start whose paths would bring two shapes within two radii is redrawn, so
the only physics is walls. Stored as descriptions and seeds, rendered on demand, exactly as G5.

**Two things are held out of training** (`held_out`): purple triangles, as in every still step,
and **a circle bouncing off the top wall**. Training shows circles bouncing off the bottom, the
left and the right, and squares and triangles bouncing off the top; a model that has learned
"reflect at a wall" rather than a lookup of what each shape did where puts the two together.

**The judge** knows the answer, because the simulator wrote it. For each of the six predicted
frames: the still-picture reader must read the right count, colour and shape, and every drawn
shape must be within `TOL` pixels of where the physics put it (blob centres matched to the true
clip's blob centres, best of every pairing). A clip is right only if all six frames are. The
positive control is the true clip against itself (error 0) and the true clip through the
autoencoder (the ceiling of anything drawn in its latent).

**Two baselines say what the number means.** `straight on`: each shape keeps the velocity the
first two frames show and never bounces, which is right on every clip with no bounce in the
predicted frames and wrong where the physics matters. `frozen`: the second frame repeated. A
model that has learned the bounce beats `straight on` on exactly the clips that bounce.

**G5c, collisions** (`world="collide"`, facts with motion `collide`): the same box, and now the
shapes hit each other too, elastically, like equal billiard balls: at contact the two swap the
part of their velocity along the line between their centres (`trajectory(..., collide=True)`,
sub-stepped `SUBSTEPS` times a frame so the moment of contact is found inside a frame). Contact
is at `CONTACT` pixels between centres, a little more than the shapes' size, so two shapes never
touch on screen and the reader always counts them apart. Clips hold two or three shapes; the
first three frames are clean (no wall, no collision), so a model given three frames reads every
velocity exactly. Held out: purple triangles, and **triangles that collide** (physics does not
depend on the shape, so a model that learned the rule rather than a picture of it carries it
over). A third baseline, `walls only`, is the bounce world's physics run from the given frames:
exactly right unless two shapes meet, so beating it is what learning collisions means.

**collide-angle** (`world="collide-angle"`): the same physics, but every shape and colour
collides in training, and held out instead are **near-vertical collisions**, one shape hitting
another from above or below (the line between centres within `VERTICAL_DEG` of vertical, recorded
as `"shape-v"`). A held-out clip's shapes are ones training saw collide and close up, which a
shape or colour held out of collisions cannot be: in this world two shapes that come close
always collide, so holding a shape out of collisions also holds it out of being seen close up.

```mermaid
flowchart LR
    S["start + velocities<br/>(seeded)"] --> P["trajectory:<br/>straight lines,<br/>reflected at walls"]
    P --> R["render 8 frames"]
    R --> C["frames 1-2<br/>(given)"]
    C --> M["flow model draws<br/>frames 3-8"]
    M --> J["reader + positions<br/>against the simulator"]
    P --> J
```

Read with: docs/26-pictures.md -- the chapter this implements; it ends with the order to read
these files in.
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import torch

from ..vision.image import _RENDER, COLOURS, IMAGE_SIZE, NUMBERS, SHAPES
from .reader import BACKGROUND, MIN_AREA, blobs, foreground, read
from .video import FRAMES, MARGIN, MAX_COUNT, RADIUS, VideoManifest, strip, write_gif

#: Frames shown to the model; it draws the rest.
CONTEXT = 2
#: Speed per axis, pixels a frame (either sign): over seven steps a shape crosses 17-38 pixels
#: of a 48-pixel box on each axis, so a bounce happens in most clips and not in all.
SPEED = (2.5, 5.5)
#: How far (pixels) a drawn shape may be from where the physics put it. The autoencoder alone
#: moves a centre by well under a pixel (`pictures bounce-read --through`).
TOL = 2.0
TOLS = (1.0, 2.0, 3.0, 4.0)             # the report also gives the verdict at these
WALLS = ("top", "bottom", "left", "right")
#: The two worlds: walls only (G5b), walls and each other (G5c). A fact's `motion` names its world.
WORLDS = ("bounce", "collide", "collide-angle")
#: G5c: centre-to-centre distance at which two shapes collide. A square's corner reaches
#: RADIUS * sqrt(2) from its centre, so two squares meeting corner to corner need more than
#: 2 * 1.42 * RADIUS (16.3 px); this leaves a visible gap whatever the shapes and the angle.
CONTACT = 2 * RADIUS + 2 * MARGIN + 3
#: Collision detection steps per frame (a shape moves at most ~0.4 px a sub-step).
SUBSTEPS = 20
#: G5c: frames with no event at all (wall or collision), so three given frames read velocities.
CLEAN = {"bounce": CONTEXT, "collide": 3, "collide-angle": 3}
#: collide-angle: a collision whose line of centres is within this many degrees of vertical (one
#: shape hitting another from above or below) is recorded as "shape-v" and held out of training.
VERTICAL_DEG = 20.0


def _lo_hi(size: int = IMAGE_SIZE) -> tuple[float, float]:
    """The box a centre stays in: a shape's edge touches the wall MARGIN pixels in."""
    return RADIUS + MARGIN, size - 1 - RADIUS - MARGIN


def world_of(fact: dict) -> str:
    """A fact's world is its motion: bounce (walls only), collide, or collide-angle (collide's
    physics with near-vertical collisions held out)."""
    m = fact.get("motion")
    return m if m in WORLDS else "bounce"


def collides_world(world: str) -> bool:
    return world != "bounce"


def start_state(count: int, seed: int, size: int = IMAGE_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """`(count, 2)` starting centres and velocities `(dy, dx)`, seeded."""
    rng = np.random.default_rng(seed)
    lo, hi = _lo_hi(size)
    p = np.stack([rng.uniform(lo, hi, count), rng.uniform(lo, hi, count)], 1)
    v = rng.uniform(*SPEED, (count, 2)) * rng.choice([-1.0, 1.0], (count, 2))
    return p, v


def trajectory(p0: np.ndarray, v0: np.ndarray, size: int = IMAGE_SIZE,
               frames: int = FRAMES, collide: bool = False) -> tuple[np.ndarray, list[tuple[int, int, str]]]:
    """`(frames, count, 2)` centres, and every bounce as `(frame, shape, wall)`: the frame is
    the first one drawn after the reflection. Straight lines, constant speed, mirror at walls.
    Rows grow downwards, so the top wall is the low row bound. With `collide`, shapes also
    bounce off each other (`_collide_path`), recorded as `(frame, shape, "shape")` for both."""
    if collide:
        return _collide_path(p0, v0, size, frames)
    lo, hi = _lo_hi(size)
    p, v = p0.astype(float).copy(), v0.astype(float).copy()
    out, events = [p.copy()], []
    for t in range(1, frames):
        p = p + v
        for i in range(len(p)):
            for ax, (lw, hw) in enumerate((("top", "bottom"), ("left", "right"))):
                if p[i, ax] < lo:
                    p[i, ax], v[i, ax] = 2 * lo - p[i, ax], -v[i, ax]
                    events.append((t, i, lw))
                elif p[i, ax] > hi:
                    p[i, ax], v[i, ax] = 2 * hi - p[i, ax], -v[i, ax]
                    events.append((t, i, hw))
        out.append(p.copy())
    return np.stack(out), events


def _collide_path(p0, v0, size, frames):
    """Walls and elastic collisions between equal shapes, `SUBSTEPS` small steps a frame. Two
    shapes closer than CONTACT and still approaching exchange the components of their velocity
    along the line between their centres (equal masses: momentum and energy both kept). The
    approach test is what stops a pair that is already separating from colliding again."""
    path, _, events = collide_states(p0, v0, size, frames)
    return path, events


def collide_states(p0, v0, size: int = IMAGE_SIZE, frames: int = FRAMES):
    """`_collide_path` that also returns each frame's velocity as the simulator holds it
    `(frames, count, 2)` -- after any bounce inside that frame, so not the frame's
    displacement. Restarting the simulator from `(path[t], vel[t])` continues the same clip
    exactly; restarting from the displacement does not when something bounced in frame t."""
    lo, hi = _lo_hi(size)
    p, v = p0.astype(float).copy(), v0.astype(float).copy()
    out, vels, events = [p.copy()], [v.copy()], []
    n = len(p)
    for t in range(1, frames):
        for _ in range(SUBSTEPS):
            p = p + v / SUBSTEPS
            for i in range(n):
                for ax, (lw, hw) in enumerate((("top", "bottom"), ("left", "right"))):
                    if p[i, ax] < lo:
                        p[i, ax], v[i, ax] = 2 * lo - p[i, ax], -v[i, ax]
                        events.append((t, i, lw))
                    elif p[i, ax] > hi:
                        p[i, ax], v[i, ax] = 2 * hi - p[i, ax], -v[i, ax]
                        events.append((t, i, hw))
            for i in range(n):
                for j in range(i + 1, n):
                    d = p[i] - p[j]
                    dist = float(np.hypot(*d))
                    if dist < CONTACT and float((v[i] - v[j]) @ d) < 0:
                        u = d / dist
                        k = float((v[i] - v[j]) @ u)
                        v[i], v[j] = v[i] - k * u, v[j] + k * u
                        w = "shape-v" if abs(u[1]) < np.sin(np.radians(VERTICAL_DEG)) else "shape"
                        events += [(t, i, w), (t, j, w)]
        out.append(p.copy())
        vels.append(v.copy())
    return np.stack(out), np.stack(vels), events


def path_of(fact: dict, seed: int, size: int = IMAGE_SIZE):
    """`(path, events)` of a stored clip, in its own world."""
    return trajectory(*start_state(fact["count"], seed, size), size,
                      collide=collides_world(world_of(fact)))


def collides(events, start: int = 0) -> bool:
    """Do two shapes meet in frames `start` onward?"""
    return any(w.startswith("shape") and t >= start for t, _, w in events)


def collides_vertically(events, start: int = 0) -> bool:
    """collide-angle: does one shape hit another from (nearly) above or below in frames
    `start` onward?"""
    return any(w == "shape-v" and t >= start for t, _, w in events)


def _apart(path: np.ndarray) -> bool:
    """No two shapes closer than two radii plus margins in any frame (so blobs never touch)."""
    return _apart_by(path, 2 * RADIUS + 2 * MARGIN + 2)


def _apart_by(path: np.ndarray, gap: float) -> bool:
    n = path.shape[1]
    if n < 2:
        return True
    d = np.sqrt(((path[:, :, None] - path[:, None]) ** 2).sum(-1)) + np.eye(n)[None] * 1e9
    return float(d.min()) >= gap


def state_of(fact: dict, seed: int, size: int = IMAGE_SIZE):
    """The clip's physics: the first start from `seed` onwards whose shapes never meet and
    do not bounce between the two given frames (so those frames show every velocity exactly:
    a reflection between them would make the displacement lie about it). Returns `(path,
    events, seed_used)`; the corpus stores `seed_used`, so this is exact."""
    world = world_of(fact)
    for s in range(seed, seed + 10_000):
        if collides_world(world):
            p0 = start_state(fact["count"], s, size)[0]
            if not _apart_by(p0[None], CONTACT + 1):      # start well apart, then anything goes
                continue
        path, events = path_of(fact, s, size)
        if world == "bounce" and not _apart(path):
            continue
        if not any(t < CLEAN[world] for t, _, _ in events):
            return path, events, s
    raise RuntimeError(f"could not place {fact} (seed {seed})")


def render_bounce(fact: dict, seed: int, size: int = IMAGE_SIZE) -> np.ndarray:
    """`(FRAMES, size, size, 3)` uint8: the shapes along their trajectory. `seed` must be one
    `state_of` accepted (the corpus stores those)."""
    path, _ = path_of(fact, seed, size)
    out = np.full((FRAMES, size, size, 3), BACKGROUND, dtype=np.uint8)
    for t in range(FRAMES):
        for cy, cx in path[t]:
            out[t][_RENDER[fact["shape"]](size, cy, cx, RADIUS)] = COLOURS[fact["colour"]]
    return out


# ---- facts, held out, captions -----------------------------------------------------------

def all_facts() -> list[dict]:
    """3 counts x 5 colours x 3 shapes = 45 descriptions, each with motion "bounce"."""
    return [{"count": n, "colour": c, "shape": s, "motion": "bounce"}
            for s in SHAPES for c in COLOURS for n in range(1, MAX_COUNT + 1)]


def held_out(fact: dict, events=None) -> str | None:
    """"purple triangles", "circles off the top" (a circle that meets the top wall anywhere in
    the clip), in the collide world "triangles colliding" (triangles that meet each other), or
    None."""
    if (fact["colour"], fact["shape"]) == ("purple", "triangle"):
        return "purple triangles"
    if world_of(fact) == "collide-angle":
        return "vertical collisions" if events and collides_vertically(events) else None
    if world_of(fact) == "collide":
        if fact["shape"] == "triangle" and events and collides(events):
            return "triangles colliding"
        return None
    if fact["shape"] == "circle" and events and any(w == "top" for _, _, w in events):
        return "circles off the top"
    return None


GROUPS = ("purple triangles", "circles off the top")
GROUPS_OF = {"bounce": GROUPS, "collide": ("purple triangles", "triangles colliding"),
             "collide-angle": ("purple triangles", "vertical collisions")}
#: Shapes in a clip: collisions need two.
COUNTS = {"bounce": (1, MAX_COUNT), "collide": (2, MAX_COUNT), "collide-angle": (2, MAX_COUNT)}


def groups_in(items: list[dict]) -> tuple[str, ...]:
    return GROUPS_OF[world_of(items[0]["fact"])] if items else GROUPS


def _things(f: dict) -> str:
    return f"{NUMBERS[f['count'] - 1]} {f['colour']} {f['shape']}" + ("" if f["count"] == 1 else "s")


#: Phrasings used in training (the first is the canonical caption).
TRAIN = {
    "canonical": lambda f: f"{_things(f)} bouncing",
    "video_of": lambda f: f"a video of {_things(f)} bouncing",
    "around": lambda f: f"{_things(f)} bouncing around",
}


def phrase(f: dict, name: str = "canonical") -> str:
    return TRAIN[name](f)


def bounces_in_prediction(events, start: int = CONTEXT) -> bool:
    """Does any shape bounce in the frames that are judged (frame index `start` onward)?"""
    return any(t >= start for t, _, _ in events)


def bounce_corpus(out_dir: str | Path, *, n_clips: int = 48000, seed: int = 0,
                  progress=print, world: str = "bounce") -> VideoManifest:
    """`n_clips` bouncing clips (description + seed), skipping both held-out things."""
    rng = np.random.default_rng(seed)
    facts, seeds, i = [], [], 0
    lo_n, hi_n = COUNTS[world]
    while len(facts) < n_clips:
        i += 1
        f = {"count": int(rng.integers(lo_n, hi_n + 1)), "colour": str(rng.choice(list(COLOURS))),
             "shape": str(rng.choice(SHAPES)), "motion": world}
        _, events, s = state_of(f, seed * 1_000_003 + i * 100)
        if held_out(f, events):
            continue
        facts.append(f)
        seeds.append(s)
    man = VideoManifest(size=IMAGE_SIZE, frames=FRAMES, facts=facts, seeds=seeds,
                        captions=[phrase(f) for f in facts],
                        built=time.strftime("%Y-%m-%d %H:%M:%S"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man.save(out / "manifest.json")
    if progress:
        progress(f"{n_clips:,} {'colliding' if collides_world(world) else 'bouncing'} clips of "
                 f"{FRAMES} frames, holding out {' and '.join(GROUPS_OF[world])} -> "
                 f"{out}/manifest.json (pixels rendered on demand)")
    return man


def test_set(n_seen: int = 900, n_each: int = 120, seed: int = 7,
             world: str = "bounce") -> list[dict]:
    """The clips every report draws: `n_seen` that training could have shown, and `n_each` of
    each held-out group. A circle's top bounce always falls in a PREDICTED frame, because
    `state_of` allows no bounce between the two given ones. Seeds are far from
    the corpus's, and the list is the same every time."""
    rng = np.random.default_rng(seed)
    groups = GROUPS_OF[world]
    lo_n, hi_n = COUNTS[world]
    want = {"seen": n_seen, **{g: n_each for g in groups}}
    got = {g: [] for g in want}
    i = 0
    while any(len(got[g]) < want[g] for g in want):
        i += 1
        if i > 200 * sum(want.values()):
            raise RuntimeError(f"test_set: after {i:,} draws still short of {want} (got "
                               f"{ {g: len(v) for g, v in got.items()} }); the physics or the "
                               "held-out rule cannot produce one of the groups")
        g_try = list(want)[i % 3]
        f = {"count": int(rng.integers(lo_n, hi_n + 1)), "colour": str(rng.choice(list(COLOURS))),
             "shape": str(rng.choice(SHAPES)), "motion": world}
        if g_try == "purple triangles":
            f["colour"], f["shape"] = "purple", "triangle"
        elif g_try == "circles off the top":
            f["shape"] = "circle"
        elif g_try == "triangles colliding":
            f["shape"] = "triangle"
        # "vertical collisions" needs no change to the fact: chance supplies them
        _, events, s = state_of(f, 900_000_007 + i * 100)
        g = held_out(f, events) or "seen"     # (state_of allows no bounce before frame 3)
        if g == g_try and len(got[g]) < want[g]:
            got[g].append({"fact": f, "seed": s, "group": g,
                           "bounces": bounces_in_prediction(events)})
    return [c for g in want for c in got[g]]


# ---- judging -----------------------------------------------------------------------------

def centres(img: np.ndarray) -> np.ndarray:
    """`(n, 2)` centres of every shape blob (at least MIN_AREA pixels)."""
    big = [b for b in blobs(foreground(img)) if len(b) >= MIN_AREA]
    return np.stack([b.mean(0) for b in big]) if big else np.zeros((0, 2))


def position_error(drawn: np.ndarray, true: np.ndarray) -> float:
    """Worst distance between drawn and true centres, best of every pairing; inf when the
    numbers differ (a lost or an extra shape has no position to be right about)."""
    if len(drawn) != len(true):
        return float("inf")
    if len(true) == 0:
        return 0.0
    return float(min(max(np.linalg.norm(drawn[list(p)] - true, axis=1))
                     for p in itertools.permutations(range(len(true)))))


def judge(drawn: np.ndarray, true: np.ndarray, fact: dict, start: int = CONTEXT) -> dict:
    """A drawn clip against the true one, on frames `start` onward (never a given frame)."""
    per, errs = [], []
    for t in range(start, FRAMES):
        r = read(drawn[t])
        per.append(all(r[k] == fact[k] for k in ("count", "colour", "shape")))
        errs.append(position_error(centres(drawn[t]), centres(true[t])))
    worst = max(errs)
    return {"looks": all(per), "where": worst <= TOL, "all": all(per) and worst <= TOL,
            "errors": [e if np.isfinite(e) else None for e in errs],
            "error": worst if np.isfinite(worst) else None,
            "mean_error": float(np.mean([e for e in errs if np.isfinite(e)])) if any(
                np.isfinite(e) for e in errs) else None}


def guess(path: np.ndarray, kind: str, given: int, t: int) -> np.ndarray:
    """Where a no-model guess puts every shape in frame index t, from the first `given` frames
    of `path` (F, n, 2): `straight on` keeps the velocity of the last two given frames, `frozen`
    repeats the last one."""
    last = path[given - 1]
    if kind == "frozen":
        return last
    if kind == "walls only":   # G5c: the bounce world's physics from the last two given frames
        return trajectory(last, last - path[given - 2], frames=t - given + 2)[0][-1]
    return last + (last - path[given - 2]) * (t - given + 1)


def baseline(fact: dict, seed: int, kind: str, given: int = CONTEXT,
             start: int | None = None) -> bool:
    """Is a no-model guess within TOL in every predicted frame? `straight on`: the velocity of
    frames 1-2, never reflected. `frozen`: frame 2 forever. Positions only (it draws nothing)."""
    # with `given` frames shown, straight on keeps the velocity of the last two of them and
    # frozen repeats the last one; judged on frames `start` onward
    start = given if start is None else start
    path, _ = path_of(fact, seed)
    for t in range(start, FRAMES):
        if max(np.linalg.norm(guess(path, kind, given, t) - path[t], axis=1)) > TOL:
            return False
    return True


#: G5c: a frame counts for `follows` only where the true path and the pass-through path
#: (walls only) are at least this far apart, so "closer to one" means something.
FOLLOW_GAP = 3.0


def follows(drawn: np.ndarray, item: dict, given: int = CONTEXT, start: int | None = None) -> list[bool]:
    """G5c: in each judged frame where a collision has made the true path and the walls-only
    path (the shapes passing through each other) differ by FOLLOW_GAP or more, are the drawn
    shapes closer to the true one? A model that ignores collisions scores near 0, one that has
    learned which way they turn near 1, whatever its error in pixels. A frame with the wrong
    number of shapes has no positions to compare and is left out."""
    start = given if start is None else start
    path, _ = path_of(item["fact"], item["seed"])
    out = []
    for t in range(start, FRAMES):
        walls = guess(path, "walls only", given, t)
        if max(np.linalg.norm(path[t] - walls, axis=1)) < FOLLOW_GAP:
            continue
        c = centres(drawn[t])
        if len(c) != len(path[t]):
            continue
        out.append(position_error(c, path[t]) < position_error(c, walls))
    return out


def _perm(a: np.ndarray, b: np.ndarray) -> list[int]:
    """The order of `b`'s rows that sits nearest `a`'s."""
    return list(min(itertools.permutations(range(len(b))),
                    key=lambda p: float(np.linalg.norm(b[list(p)] - a, axis=1).sum())))


def _matched(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`b`'s rows reordered to sit nearest `a`'s (the same shapes, one frame later)."""
    return b[_perm(a, b)]


_OFFSETS: dict = {}


def centroid_offset(shape: str, size: int = IMAGE_SIZE) -> np.ndarray:
    """Where a shape's blob centre sits relative to the centre it was drawn at, averaged over
    sub-pixel placements (a triangle's centroid is below its nominal centre). The physics moves
    the nominal centre, so a reader of blob centres must undo this before simulating."""
    if shape not in _OFFSETS:
        offs = []
        for dy in np.linspace(0, 1, 5, endpoint=False):
            for dx in np.linspace(0, 1, 5, endpoint=False):
                cy, cx = size / 2 + dy, size / 2 + dx
                ys, xs = np.nonzero(_RENDER[shape](size, cy, cx, RADIUS))
                offs.append((ys.mean() - cy, xs.mean() - cx))
        _OFFSETS[shape] = np.mean(offs, 0)
    return _OFFSETS[shape]


def from_pixels(true_clip: np.ndarray, item: dict, given: int = CONTEXT, start: int | None = None,
                reader=None) -> bool:
    """G5c's fourth baseline, "simulator from pixels": read every shape's centre off the given
    frames of the TRUE clip (`reader`, default `centres`), fit a straight line through them
    (least squares over the given frames: rendered centres are whole-pixel-ish, so two frames
    alone misread the speed), and run the exact simulator forward from the fitted position and
    velocity. It is what a perfect physicist who could only see the pixels would draw, so it says
    how much of a model's miss the frames themselves cannot settle. Positions only, like the
    others; False if the given frames show the wrong number of shapes."""
    start = given if start is None else start
    reader = reader or centres
    n = item["fact"]["count"]
    seen = [reader(true_clip[t]) for t in range(given)]
    if any(len(c) != n for c in seen):
        return False
    P = [seen[0]]
    for c in seen[1:]:
        P.append(_matched(P[-1], c))
    P = np.stack(P)                                            # (given, n, 2)
    tt = np.arange(given, dtype=float)[:, None, None]
    v = ((tt - tt.mean()) * (P - P.mean(0))).sum(0) / ((tt - tt.mean()) ** 2).sum()
    off = centroid_offset(item["fact"]["shape"])
    last = P.mean(0) + v * (given - 1 - tt.mean()) - off      # fitted nominal centre, last given frame
    pred, _ = trajectory(last, v, frames=FRAMES - given + 1,
                         collide=collides_world(world_of(item["fact"])))
    pred = pred + off                                          # back to where the blobs will be
    # held to the true clip's blob centres, best pairing, exactly as a drawing is judged (a
    # triangle's blob centre is not its nominal centre, and blobs come in scan order)
    return all(position_error(pred[t - given + 1], reader(true_clip[t])) <= TOL
               for t in range(start, FRAMES))


def bounces_from(item: dict, start: int) -> bool:
    """Whether this clip bounces in the frames judged from `start` on. Recomputed from the
    simulator, never read from the item: an item's stored `bounces` is for the corpus's own
    two given frames, and a clip judged from frame 4 can bounce only between frames 2 and 3."""
    return bounces_in_prediction(path_of(item["fact"], item["seed"])[1], start)


def collides_from(item: dict, start: int) -> bool:
    """G5c: whether two shapes meet in the frames judged from `start` on (from the simulator)."""
    return collides(path_of(item["fact"], item["seed"])[1], start)


# ---- the state head (G5c): what the model believes, read out as numbers ---------------------

def clip_state(fact: dict, seed: int, slots: int = MAX_COUNT) -> tuple[np.ndarray, np.ndarray]:
    """`(FRAMES, slots, 4)` float32: every shape's nominal centre (row, col) and velocity in
    each frame, and `(slots,)` bool: which slots hold a shape (the first `count`). Velocity is
    the displacement since the previous frame (frame 1 takes frame 2's), so it is what the
    pictures can show, collisions and wall bounces included. Pixels; `flow.state_units` turns
    it into what the head regresses."""
    path, _ = path_of(fact, seed)                                   # (F, n, 2)
    vel = np.diff(path, axis=0)
    vel = np.concatenate([vel[:1], vel], 0)
    out = np.zeros((FRAMES, slots, 4), dtype=np.float32)
    n = path.shape[1]
    out[:, :n, :2], out[:, :n, 2:] = path, vel
    return out, np.arange(slots) < n


def corpus_states(latents: str | Path, corpus: str | Path | None = None,
                  progress=print) -> tuple[np.ndarray, np.ndarray]:
    """Every clip's `clip_state`, `(N, FRAMES, S, 4)` and `(N, S)`, cached as
    `<latents>/state.npy` + `state_mask.npy` (simulated once: about a minute for 48k clips).
    The corpus is the one the latents were encoded from unless given."""
    import json
    d = Path(latents)
    f, fm = d / "state.npy", d / "state_mask.npy"
    corpus = corpus or json.loads((d / "meta.json").read_text())["corpus"]
    man = VideoManifest.load(Path(corpus) / "manifest.json")
    if f.is_file() and fm.is_file():
        st, mk = np.load(f), np.load(fm)
        if len(st) == man.n_images:
            return st, mk
    t0 = time.time()
    pairs = [clip_state(fa, se) for fa, se in zip(man.facts, man.seeds)]
    st = np.stack([a for a, _ in pairs])
    mk = np.stack([b for _, b in pairs])
    np.save(f, st)
    np.save(fm, mk)
    if progress:
        progress(f"simulated the state of {len(st):,} clips in {time.time() - t0:.0f}s -> {f}")
    return st, mk


def contact_frames(events, slots: int = MAX_COUNT, frames: int = FRAMES) -> np.ndarray:
    """`(frames, slots)` bool: the frames around each shape's collisions with another shape --
    the frame before (the approach), the frame of it (the motion into frame t bounced) and the
    frame after (its displacement still shows the turn). Wall bounces are not marked: the
    dynamics already carries those to ~0.2 px, and collisions are where a quarter pixel decides
    the clip (docs/26 § Where the dynamics loses)."""
    out = np.zeros((frames, slots), dtype=bool)
    for t, i, w in events:
        if w.startswith("shape") and i < slots:
            out[max(t - 1, 0):min(t + 2, frames), i] = True
    return out


def corpus_contacts(latents: str | Path, corpus: str | Path | None = None,
                    progress=print) -> np.ndarray:
    """Every clip's `contact_frames`, `(N, FRAMES, S)`, cached as `<latents>/contact.npy`
    (simulated once, about a minute for 48k clips)."""
    import json
    d = Path(latents)
    f = d / "contact.npy"
    corpus = corpus or json.loads((d / "meta.json").read_text())["corpus"]
    man = VideoManifest.load(Path(corpus) / "manifest.json")
    if f.is_file():
        c = np.load(f)
        if len(c) == man.n_images:
            return c
    t0 = time.time()
    c = np.stack([contact_frames(path_of(fa, se)[1]) for fa, se in zip(man.facts, man.seeds)])
    np.save(f, c)
    if progress:
        progress(f"marked the collisions of {len(c):,} clips in {time.time() - t0:.0f}s -> {f}")
    return c


def head_verdict(state: np.ndarray, true_clip: np.ndarray, item: dict, start: int) -> tuple[bool, float | None]:
    """The head's reading of one clip (`(FRAMES, S, 4)` pixels) judged exactly as a drawing
    is: its first `count` slots, moved by the shape's centroid offset (a triangle's blob centre
    is not its nominal centre), against the TRUE clip's blob centres, best pairing per frame,
    every judged frame within TOL. Returns (verdict, worst error)."""
    n = item["fact"]["count"]
    off = centroid_offset(item["fact"]["shape"])
    errs = [position_error(state[t, :n, :2] + off, centres(true_clip[t]))
            for t in range(start, FRAMES)]
    worst = max(errs)
    return worst <= TOL, (worst if np.isfinite(worst) else None)


def score(items: list[dict], drawn: np.ndarray | None, true: np.ndarray, given: int = CONTEXT,
          start: int | None = None, rows: list[dict] | None = None,
          heads: np.ndarray | None = None) -> dict:
    """Shares over each group, the seen clips split by whether they bounce in the judged
    frames, both baselines on the same clips, and the per-clip string that pairs reports.
    `given`: frames the model was shown; `start`: first judged frame (>= given), so a model
    shown two frames can be judged on the same frames as one shown three. `rows`: verdicts
    already made (the consensus of several draws, which is positions rather than a picture);
    then `drawn` may be None and `follows` is left out. `heads`: a state-head model's own
    reading of every clip (`(N, FRAMES, S, 4)` pixels), judged as one more column, "state
    head", beside the baselines: the numbers the model believes, without drawing them."""
    start = given if start is None else start
    if start < given:
        raise ValueError(f"cannot judge frame {start + 1}: the model was given it")
    if rows is None:
        rows = [judge(d, t, it["fact"], start) for d, t, it in zip(drawn, true, items)]
    world = world_of(items[0]["fact"]) if items else "bounce"
    kinds = ("straight on", "frozen") + (("walls only",) if collides_world(world) else ())
    base = {k: [baseline(it["fact"], it["seed"], k, given, start) for it in items] for k in kinds}
    if collides_world(world):     # G5c: the exact physics, started from what the pixels show
        base["from pixels"] = [from_pixels(t, it, given, start) for t, it in zip(true, items)]
    head = None
    if heads is not None:         # G5c: the model's state head, judged like a drawing
        head = [head_verdict(h, t, it, start) for h, t, it in zip(heads, true, items)]
        base["state head"] = [v for v, _ in head]
    bounced = [bounces_from(it, start) for it in items]
    met = [collides_from(it, start) for it in items]

    judged = [it | {"bounces": b, "meets": m}                # events in the judged frames
              for it, b, m in zip(items, bounced, met)]
    fol = ([follows(d, it, given, start) for d, it in zip(drawn, items)]
           if collides_world(world) and drawn is not None else [[] for _ in items])

    def share(sel):
        idx = [i for i, it in enumerate(judged) if sel(it)]
        if not idx:
            return None
        errs = [rows[i]["error"] for i in idx if rows[i]["error"] is not None]
        # median distance from the physics in each predicted frame: a velocity read slightly
        # wrong grows linearly here, a missed bounce jumps
        by_frame = [float(np.median(f)) if (f := [rows[i]["errors"][k] for i in idx
                                                  if rows[i]["errors"][k] is not None]) else None
                    for k in range(FRAMES - start)]
        return {"n": len(idx), "all": float(np.mean([rows[i]["all"] for i in idx])),
                "looks": float(np.mean([rows[i]["looks"] for i in idx])),
                "where": float(np.mean([rows[i]["where"] for i in idx])),
                "median_error": float(np.median(errs)) if errs else None,
                "error_by_frame": by_frame,
                # the same verdict at other tolerances: how near are the misses?
                "all_at": {str(t): float(np.mean([rows[i]["looks"] and rows[i]["error"] is not None
                                                  and rows[i]["error"] <= t for i in idx]))
                           for t in TOLS},
                **{k: float(np.mean([base[k][i] for i in idx])) for k in base},
                # G5c: share of after-collision frames whose shapes are closer to the physics
                # than to passing through each other (None outside the collide world)
                **({"follows": (float(np.mean(f)) if (f := [x for i in idx for x in fol[i]]) else None),
                    "follow_frames": len(f)} if collides_world(world) else {})}
    out = {"seen": share(lambda it: it["group"] == "seen"),
           "seen_bouncing": share(lambda it: it["group"] == "seen" and it["bounces"]),
           "seen_straight": share(lambda it: it["group"] == "seen" and not it["bounces"]),
           "held_out": {g: share(lambda it, g=g: it["group"] == g) for g in groups_in(items)},
           "correct": "".join("1" if r["all"] else "0" for r in rows),
           # each clip's worst distance from the physics (None: a shape missing or extra)
           "worst": [None if r["error"] is None else round(r["error"], 2) for r in rows],
           "world": world}
    if head is not None:          # pairs the head with the drawings (and two heads) clip by clip
        out["head_correct"] = "".join("1" if v else "0" for v, _ in head)
        out["head_worst"] = [None if e is None else round(e, 2) for _, e in head]
    if collides_world(world):
        out["seen_colliding"] = share(lambda it: it["group"] == "seen" and it["meets"])
        out["seen_apart"] = share(lambda it: it["group"] == "seen" and not it["meets"])
    return out


# ---- drawing and reports -----------------------------------------------------------------

@torch.no_grad()
def context_latents(coder, clips: np.ndarray, fc, device="cpu") -> torch.Tensor:
    """The first CONTEXT frames of true clips -> the normalised latent the model is given."""
    from ..vision.image import to_tensor
    from .latents import picture_latent, stats_tensors
    n = clips.shape[0]
    x = torch.from_numpy(to_tensor(clips[:, :fc.context_frames].reshape(-1, *clips.shape[2:])))
    z = picture_latent(coder, x.to(device)).float()
    m, s = stats_tensors(fc.latent_mean, fc.latent_std, device)
    z = (z - m) / s
    return z.reshape(n, fc.context_frames, *z.shape[1:])


def draw_from(model, tokenizer, items: list[dict], *, guidance: float = 1.0, seed: int = 0,
              steps: int | None = None, device: str = "cpu", batch: int = 32,
              phrasing: str = "canonical", states: list | None = None,
              state_from: str = "head", head_reads: int = 1,
              given_states: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Each item's true clip, and the model's: its first frames given, the rest drawn. With
    `states` (a state-head model), the head's reading of every clip is appended to it.

    A model that draws from the state (`flow.state_cond`) is told each clip's shape count and
    fills its state tokens from its own head; `state_from="truth"` hands it the simulator's
    state instead, which measures how closely the drawing follows the numbers it is given
    (the best drawing from numbers can do), never a result. `head_reads` > 1 averages that
    many readings of a `state_t0` head (`flow.read_head`); a state_cond model draws from the
    average. `state_from="rollout"` fills the tokens from `given_states` (`(N, FRAMES, S, 4)`
    pixels, made by `rollout.carry_forward`: the shape reader on the given frames, rolled on
    by the learned dynamics)."""
    from .flow import draw
    if state_from not in ("head", "truth", "rollout"):
        raise ValueError(f"state_from is head, truth or rollout, not {state_from!r}")
    if state_from == "rollout" and given_states is None:
        raise ValueError("state_from='rollout' draws from given_states (rollout.carry_forward)")
    cond = getattr(model.fc, "state_cond", False)
    if state_from != "head" and not cond:
        raise ValueError("only a model that draws from the state (flow.state_cond) takes one")
    true = np.stack([render_bounce(it["fact"], it["seed"]) for it in items])
    out = []
    for i in range(0, len(items), batch):
        part = items[i:i + batch]
        ctx = context_latents(tokenizer, true[i:i + batch], model.fc, device)
        extra = {}
        if cond and state_from == "truth":
            pairs = [clip_state(it["fact"], it["seed"], model.fc.state_slots) for it in part]
            extra["given_state"] = (torch.from_numpy(np.stack([a for a, _ in pairs])),
                                    torch.from_numpy(np.stack([m for _, m in pairs])))
        elif cond and state_from == "rollout":
            S = model.fc.state_slots
            extra["given_state"] = (
                torch.from_numpy(np.asarray(given_states[i:i + batch], dtype=np.float32)),
                torch.from_numpy(np.stack([np.arange(S) < it["fact"]["count"] for it in part])))
        elif cond or head_reads > 1:
            extra["counts"] = [it["fact"]["count"] for it in part]
        if head_reads > 1:
            extra["head_reads"] = head_reads
        out.append(draw(model, [phrase(it["fact"], phrasing) for it in part],
                        guidance=guidance, steps=steps, seed=seed + i, device=device,
                        tokenizer=tokenizer, batch=batch, context=ctx, states=states, **extra))
    return true, np.concatenate(out)


def report(model, tokenizer, *, n_seen: int = 900, n_each: int = 120, guidance: float = 1.0,
           steps: int | None = None, seed: int = 0, device: str = "cpu",
           batch: int = 32, judge_from: int | None = None,
           world: str = "bounce", state_from: str = "head",
           head_reads: int = 1, rollout: tuple | None = None) -> tuple[dict, np.ndarray, np.ndarray]:
    """Draw the test set once and judge it from frame index `judge_from` (default: the first
    frame the model draws). Returns (report, true clips, drawn clips)."""
    given = model.fc.context_frames
    start = given if judge_from is None else judge_from
    items = test_set(n_seen, n_each, world=world)
    t0 = time.time()
    states = ([] if getattr(model, "state_head", None) is not None and state_from == "head"
              else None)
    given_states = None
    if state_from == "rollout":
        # G5c: the reader on the given frames, the learned dynamics from the last one; the
        # rolled numbers are both what is drawn from and the "state head" column
        from .rollout import carry_forward
        if rollout is None:
            raise ValueError("state_from='rollout' needs rollout=(reader, dynamics)")
        true0 = np.stack([render_bounce(it["fact"], it["seed"]) for it in items])
        # rollout = (reader, dynamics) over this model, or (reader, dynamics, the model the
        # reader was trained beside, its coder) when another model draws from the numbers
        reader, dyn = rollout[:2]
        rmodel, rcoder = rollout[2:] if len(rollout) == 4 else (model, tokenizer)
        given_states = np.stack([r["reader+learned"] for r in
                                 carry_forward(rmodel, rcoder, reader, dyn, items, true0, device)])
    true, drawn = draw_from(model, tokenizer, items, guidance=guidance, seed=seed, steps=steps,
                            device=device, batch=batch, states=states, state_from=state_from,
                            head_reads=head_reads, given_states=given_states)
    heads = torch.cat(states).numpy() if states else given_states
    r = score(items, drawn, true, given, start, heads=heads)
    r.update({"items": items, "guidance": guidance, "steps": steps, "seed": seed,
              "tol": TOL, "context": given, "judged_from": start, "state_from": state_from,
              "head_reads": head_reads, "seconds": round(time.time() - t0, 1)})
    return r, true, drawn


# ---- several draws per clip: how much of the miss is the sampler's own noise? -----------

#: draw k of a clip is seeded `seed + k * DRAW_SEED`, so draw 0 is exactly the one-draw report
DRAW_SEED = 1_000_003


def pool(centres_k: list[np.ndarray], true_c: np.ndarray) -> tuple[float, tuple | None]:
    """One frame of one clip, drawn K times. `centres_k`: the centres of every draw that looks
    right (count, colour, shape); `true_c`: the physics. Returns the consensus's error (the
    draws' centres averaged, each draw matched to the first one's order -- never to the truth,
    which would leak where the answer is) and, with two or more draws, the decomposition

        mean over draws |draw - truth|^2  =  |average - truth|^2  +  mean over draws |draw - average|^2
                 single^2                  =        bias^2         +            spread^2

    as (single^2, bias^2, spread^2), each a mean over shapes. It is an identity, not an
    estimate: spread is the part averaging draws would remove, bias the part it never can."""
    if not centres_k:
        return float("inf"), None
    ref = centres_k[0]
    A = np.stack([ref] + [_matched(ref, c) for c in centres_k[1:]])       # (K, n, 2)
    mean = A.mean(0)
    err = position_error(mean, true_c)
    if len(A) < 2:
        return err, None
    order = _perm(true_c, mean)                       # the same shape for every draw and the mean
    A, mean = A[:, order], mean[order]
    single = float(((A - true_c) ** 2).sum(-1).mean())
    bias = float(((mean - true_c) ** 2).sum(-1).mean())
    spread = float(((A - mean) ** 2).sum(-1).mean())
    return err, (single, bias, spread)


def _read_draw(clip: np.ndarray, fact: dict, start: int) -> list[tuple[bool, np.ndarray]]:
    """(looks right, centres) for every judged frame of one drawn clip."""
    out = []
    for t in range(start, FRAMES):
        r = read(clip[t])
        out.append((all(r[k] == fact[k] for k in ("count", "colour", "shape")), centres(clip[t])))
    return out


def _selections(items: list[dict], start: int) -> dict[str, list[int]]:
    met = [collides_from(it, start) for it in items]
    out = {"seen": [i for i, it in enumerate(items) if it["group"] == "seen"]}
    if items and collides_world(world_of(items[0]["fact"])):
        out["seen_colliding"] = [i for i in out["seen"] if met[i]]
        out["seen_apart"] = [i for i in out["seen"] if not met[i]]
    for g in groups_in(items):
        out[g] = [i for i, it in enumerate(items) if it["group"] == g]
    return out


def several(items: list[dict], drawn_k: list[np.ndarray], true: np.ndarray, given: int = CONTEXT,
            start: int | None = None) -> dict:
    """K drawings of every clip -> the consensus report (positions averaged over the draws that
    look right; its `correct` pairs with the one-draw report of draw 0), plus `best_of` (any one
    draw right: an oracle, it needs the truth to pick) and `noise` (bias and spread, `pool`)."""
    start = given if start is None else start
    K = len(drawn_k)
    reads = [[_read_draw(d[i], it["fact"], start) for i, it in enumerate(items)] for d in drawn_k]
    rows, terms, best = [], [], []
    for i, it in enumerate(items):
        errs, per, tm, ok = [], [], [], [True] * K
        for j, t in enumerate(range(start, FRAMES)):
            tc = centres(true[i, t])
            good = [c for k in range(K) if reads[k][i][j][0]
                    and len(c := reads[k][i][j][1]) == len(tc)]
            e, d = pool(good, tc)
            errs.append(e)
            per.append(bool(good))
            tm.append(d)
            for k in range(K):
                lk, c = reads[k][i][j]
                ok[k] = ok[k] and lk and position_error(c, tc) <= TOL
        worst = max(errs)
        finite = [e for e in errs if np.isfinite(e)]
        rows.append({"looks": all(per), "where": worst <= TOL, "all": all(per) and worst <= TOL,
                     "errors": [e if np.isfinite(e) else None for e in errs],
                     "error": worst if np.isfinite(worst) else None,
                     "mean_error": float(np.mean(finite)) if finite else None})
        terms.append(tm)
        best.append(any(ok))
    rep = score(items, None, true, given, start, rows=rows)
    sel = _selections(items, start)

    def noise(idx):
        cells = [terms[i][j] for i in idx for j in range(FRAMES - start) if terms[i][j]]
        if not cells:
            return None
        s, b, p = (float(np.sum([c[x] for c in cells])) for x in range(3))
        by = []
        for j in range(FRAMES - start):
            cj = [terms[i][j] for i in idx if terms[i][j]]
            by.append(None if not cj else {
                "single": float(np.sqrt(np.mean([c[0] for c in cj]))),
                "bias": float(np.sqrt(np.mean([c[1] for c in cj]))),
                "spread": float(np.sqrt(np.mean([c[2] for c in cj])))})
        return {"frames": len(cells), "single": float(np.sqrt(s / len(cells))),
                "bias": float(np.sqrt(b / len(cells))), "spread": float(np.sqrt(p / len(cells))),
                "spread_share": p / s if s else None, "by_frame": by}

    rep["noise"] = {g: noise(idx) for g, idx in sel.items()}
    rep["best_of"] = {"correct": "".join("1" if b else "0" for b in best),
                      **{g: (float(np.mean([best[i] for i in idx])) if idx else None)
                         for g, idx in sel.items()}}
    rep["draws"] = K
    return rep


def draws_report(model, tokenizer, *, draws: int = 8, n_seen: int = 900, n_each: int = 120,
                 guidance: float = 1.0, steps: int | None = None, seed: int = 0,
                 device: str = "cpu", batch: int = 32, judge_from: int | None = None,
                 world: str = "bounce") -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Draw every test clip `draws` times. Returns (consensus report, the one-draw report of
    draw 0 -- identical to `report` with the same seed --, true clips, draw 0's clips)."""
    if draws < 2:
        raise ValueError("several draws means at least two")
    given = model.fc.context_frames
    start = given if judge_from is None else judge_from
    items = test_set(n_seen, n_each, world=world)
    t0 = time.time()
    drawn_k = []
    for k in range(draws):
        true, d = draw_from(model, tokenizer, items, guidance=guidance, steps=steps,
                            seed=seed + k * DRAW_SEED, device=device, batch=batch)
        drawn_k.append(d)
    meta = {"items": items, "guidance": guidance, "steps": steps, "seed": seed, "tol": TOL,
            "context": given, "judged_from": start, "seconds": round(time.time() - t0, 1)}
    first = score(items, drawn_k[0], true, given, start) | meta
    rep = several(items, drawn_k, true, given, start) | meta
    return rep, first, true, drawn_k[0]


def gallery(true: np.ndarray, drawn: np.ndarray, rep: dict, stem: Path) -> list[str]:
    """Beside the report: a still of true-above-drawn pairs for bouncing clips of each group,
    and a GIF of drawn clips."""
    from ..vision.image import write_png
    items = rep["items"]
    stem.parent.mkdir(parents=True, exist_ok=True)
    pick = []
    world = world_of(items[0]["fact"])
    for g in ("seen", *groups_in(items)):     # clips where the physics matters
        pick += [i for i, it in enumerate(items) if it["group"] == g and
                 (collides_from(it, rep.get("judged_from", CONTEXT)) if collides_world(world)
                  else it["bounces"])][:4]
    pairs = np.stack([x for i in pick for x in (true[i], drawn[i])])
    write_png(f"{stem}-pairs.png", strip(pairs, scale=2))
    write_gif(f"{stem}-drawn.gif", drawn[pick], cols=4)
    return [f"{stem.name}-pairs.png", f"{stem.name}-drawn.gif"]


def compare(a: dict, b: dict, a_head: bool = False, b_head: bool = False) -> dict:
    """Two bounce reports paired clip by clip (same test set and seed). `a_head` / `b_head`:
    pair that report's STATE HEAD verdicts instead of its drawings, so a model's drawings can
    be set against its own numbers (pass the same report twice) or against another's."""
    from ..eval.versus import sign_test
    for r, on, name in ((a, a_head, "a"), (b, b_head, "b")):
        if on and "head_correct" not in r:
            raise ValueError(f"report {name} has no state head (only a flow.state_weight model's does)")
    ka, kb = ("head_correct" if a_head else "correct"), ("head_correct" if b_head else "correct")
    if a["items"] != b["items"] or a.get("seed") != b.get("seed"):
        raise ValueError("the reports drew different clips or seeds; they cannot be paired")
    fa, fb = (r.get("judged_from", r.get("context", CONTEXT)) for r in (a, b))
    if fa != fb:
        raise ValueError(f"the reports judged different frames (from frame {fa + 1} vs {fb + 1}); "
                         f"re-run one with --judge-from {max(fa, fb) + 1}")
    out = {}
    bounced = [bounces_from(it, fa) for it in a["items"]]
    met = [collides_from(it, fa) for it in a["items"]]
    groups = {"seen": lambda it: it["group"] == "seen",
              "seen, bouncing": lambda it: it["group"] == "seen" and bounced[it["_i"]]}
    if collides_world(world_of(a["items"][0]["fact"])):
        groups["seen, colliding"] = lambda it: it["group"] == "seen" and met[it["_i"]]
    groups |= {g: (lambda it, g=g: it["group"] == g) for g in groups_in(a["items"])}
    for name, sel in groups.items():
        idx = [i for i, it in enumerate(a["items"]) if sel(it | {"_i": i})]
        ca, cb = [a[ka][i] for i in idx], [b[kb][i] for i in idx]
        b_only = sum(u == "0" and v == "1" for u, v in zip(ca, cb))
        a_only = sum(u == "1" and v == "0" for u, v in zip(ca, cb))
        out[name] = {"n": len(idx), "a": ca.count("1") / len(idx), "b": cb.count("1") / len(idx),
                     "b_only": b_only, "a_only": a_only, "p": sign_test(b_only, a_only)}
    return out
