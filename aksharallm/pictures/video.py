"""G5: short videos of moving shapes, made from a caption and judged frame by frame.

Every step of the picture line so far drew one still picture. G5 draws eight of them that
belong together: "two red circles moving left" is two red circles in every frame, the same two,
a few pixels further left each time. That is what a text-to-video model has to get right on top
of a text-to-image one, and on this corpus every part of it can be checked exactly.

**The corpus** is rendered, not downloaded, from a description we chose (`all_facts`):

    count   1-3            colour  5 (vision/image.py)     shape  circle / square / triangle
    motion  left / right / up / down, 3 pixels a frame, 8 frames (21 pixels in all)

The shapes move together at one speed, start where the whole path stays inside the frame and
never touch each other. A clip is stored as its description and a seed (`VideoManifest`), and
rendered again whenever its pixels are needed: 48,000 clips of 8 frames would be 4.7 GB of
pixels for something `render_clip` makes in a millisecond.

**Two combinations are held out** of training and drawn only when scoring (`HELD_OUT`):
purple triangles (the same test as every still step, G1-G4) and **circles moving up**, which
asks the new question: a model that has seen circles moving every other way, and squares and
triangles moving up, has to put the two together.

**The judge** is the rule-based reader of the still pictures (`reader.py`), run on every frame,
plus one new rule for motion: the centre of all the shapes, first frame against last. A clip
says its caption only if **every** frame reads the right count, colour and shape and the shapes
moved the right way, at least half the distance the corpus moves them (`MIN_TRAVEL`). So a
clip that flickers, loses a shape for one frame or stands still fails, however good its best
frame looks. The positive control is the corpus itself: `read_clip` must be right on every
original (`tests/test_video.py`, and `pictures video-read` before any run spends the card).

```mermaid
flowchart LR
    F["two red circles moving left"] --> R["render 8 frames<br/>(seeded)"]
    R --> E["each frame through the<br/>shapes autoencoder (G3b)"]
    E --> L["8 x 8x8x8 latent<br/>(normalised)"]
    L --> T["flow model over 8 x 64 tokens<br/>+ frame embedding"]
    T --> D["decode each frame"]
    D --> J["reader on every frame<br/>+ motion of the centre"]
```

Read with: docs/26-pictures.md -- the chapter this implements; it ends with the order to read
these files in.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..vision.image import _RENDER, COLOURS, IMAGE_SIZE, NUMBERS, SHAPES
from .reader import BACKGROUND, MIN_AREA, blobs, foreground, read

FRAMES = 8
#: Pixels a frame. 21 pixels over the clip: a third of the picture, plain to see and to read.
STEP = 3.0
MOTIONS = ("left", "right", "up", "down")
#: (dy, dx) per motion; image rows grow downwards, so "up" is a negative row step.
VELOCITY = {"left": (0.0, -STEP), "right": (0.0, STEP), "up": (-STEP, 0.0), "down": (STEP, 0.0)}
MAX_COUNT = 3
#: Half-size of a shape: the shapes corpus's, so the reader's thresholds hold unchanged.
RADIUS = IMAGE_SIZE * 0.09
#: Space kept free around every shape (edge of the frame, and between two shapes).
MARGIN = 2.0
#: The centre must move at least this far the right way, first frame to last: half of the
#: 21 pixels the corpus moves, so "moved left a little" is not "moving left".
MIN_TRAVEL = STEP * (FRAMES - 1) / 2

#: (name, predicate) for every held-out combination.
HELD_OUT: dict[str, callable] = {
    "purple triangles": lambda f: (f["colour"], f["shape"]) == ("purple", "triangle"),
    "circles moving up": lambda f: (f["shape"], f["motion"]) == ("circle", "up"),
}


def held_out(fact: dict) -> str | None:
    return next((name for name, p in HELD_OUT.items() if p(fact)), None)


def all_facts() -> list[dict]:
    """Every clip the corpus can say: 3 counts x 5 colours x 3 shapes x 4 motions = 180."""
    return [{"count": n, "colour": c, "shape": s, "motion": m}
            for m in MOTIONS for s in SHAPES for c in COLOURS for n in range(1, MAX_COUNT + 1)]


def random_fact(rng) -> dict:
    return {"count": int(rng.integers(1, MAX_COUNT + 1)), "colour": str(rng.choice(list(COLOURS))),
            "shape": str(rng.choice(SHAPES)), "motion": str(rng.choice(MOTIONS))}


# ---- captions ----------------------------------------------------------------------------

def _things(f: dict) -> str:
    return f"{NUMBERS[f['count'] - 1]} {f['colour']} {f['shape']}" + ("" if f["count"] == 1 else "s")


def _move(f: dict) -> str:
    return "moves" if f["count"] == 1 else "move"


#: Phrasings used in training (the first is the canonical caption) and one never trained on.
TRAIN: dict[str, callable] = {
    "canonical": lambda f: f"{_things(f)} moving {f['motion']}",
    "video_of": lambda f: f"a video of {_things(f)} moving {f['motion']}",
    "that_move": lambda f: f"{_things(f)} that {_move(f)} {f['motion']}",
    "watch": lambda f: f"watch {_things(f)} move {f['motion']}",
}
HELD_OUT_PHRASINGS: dict[str, callable] = {
    "going": lambda f: f"{_things(f)} going {f['motion']}",
}


def phrase(f: dict, name: str = "canonical") -> str:
    return (TRAIN.get(name) or HELD_OUT_PHRASINGS[name])(f)


def caption_of(f: dict) -> str:
    return phrase(f, "canonical")


# ---- rendering ---------------------------------------------------------------------------

def start_positions(fact: dict, seed: int, size: int = IMAGE_SIZE) -> np.ndarray:
    """`(count, 2)` starting centres `(y, x)`: the whole path inside the frame, no two shapes
    closer than two radii plus a margin (they move together, so they never meet later)."""
    rng = np.random.default_rng(seed)
    dy, dx = VELOCITY[fact["motion"]]
    travel_y, travel_x = dy * (FRAMES - 1), dx * (FRAMES - 1)
    lo, hi = RADIUS + MARGIN, size - 1 - RADIUS - MARGIN
    ylo, yhi = lo - min(travel_y, 0), hi - max(travel_y, 0)
    xlo, xhi = lo - min(travel_x, 0), hi - max(travel_x, 0)
    apart = 2 * RADIUS + 2 * MARGIN + 2
    for _ in range(10_000):
        pts = np.stack([rng.uniform(ylo, yhi, fact["count"]), rng.uniform(xlo, xhi, fact["count"])], 1)
        d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)) + np.eye(len(pts)) * 1e9
        if d.min() >= apart:
            return pts
    raise RuntimeError(f"could not place {fact} (seed {seed})")


def render_clip(fact: dict, seed: int, size: int = IMAGE_SIZE) -> np.ndarray:
    """`(FRAMES, size, size, 3)` uint8: the shapes at their starting centres, moved by the
    motion's velocity every frame."""
    pts = start_positions(fact, seed, size)
    dy, dx = VELOCITY[fact["motion"]]
    out = np.full((FRAMES, size, size, 3), BACKGROUND, dtype=np.uint8)
    for t in range(FRAMES):
        for cy, cx in pts:
            out[t][_RENDER[fact["shape"]](size, cy + dy * t, cx + dx * t, RADIUS)] = COLOURS[fact["colour"]]
    return out


# ---- reading a clip back -----------------------------------------------------------------

def centre(img: np.ndarray) -> np.ndarray | None:
    """`(y, x)` mean of every shape pixel (blobs of at least MIN_AREA), or None if there are none."""
    big = [b for b in blobs(foreground(img)) if len(b) >= MIN_AREA]
    return np.concatenate(big).mean(0) if big else None


def motion_of(frames: np.ndarray) -> str:
    """left / right / up / down from the centre's path, first frame to last; "still" when it
    moved less than MIN_TRAVEL, "lost" when either end has no shape at all."""
    a, b = centre(frames[0]), centre(frames[-1])
    if a is None or b is None:
        return "lost"
    dy, dx = b - a
    if max(abs(dy), abs(dx)) < MIN_TRAVEL:
        return "still"
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def read_clip(frames: np.ndarray) -> dict:
    """Every frame read as a still picture, and the motion."""
    return {"frames": [read(f) for f in frames], "motion": motion_of(frames)}


def judge_clip(frames: np.ndarray, fact: dict) -> dict:
    """One boolean per attribute: count, colour and shape must be right in EVERY frame;
    `steady` is the share of frames that read all three right."""
    got = read_clip(frames)
    per = [{k: r[k] == fact[k] for k in ("count", "colour", "shape")} for r in got["frames"]]
    out = {k: all(p[k] for p in per) for k in ("count", "colour", "shape")}
    out["motion"] = got["motion"] == fact["motion"]
    out["all"] = all(out.values())
    out["steady"] = float(np.mean([all(p.values()) for p in per]))
    out["read_motion"] = got["motion"]
    return out


ATTRS = ("count", "colour", "shape", "motion")


def judge_clips(facts: list[dict], clips: np.ndarray, k: int) -> dict:
    """`facts` (each drawn `k` times, in order) against `clips`: shares of `all` and of each
    attribute over the seen facts, over each held-out combination, and per item (`correct`, a
    string of 0/1 in drawing order, which is what makes two reports pairable)."""
    rows = [judge_clip(c, facts[i // k]) for i, c in enumerate(clips)]

    def share(sel):
        sel = [r for i, r in enumerate(rows) if sel(facts[i // k])]
        if not sel:
            return None
        d = {a: float(np.mean([r[a] for r in sel])) for a in ATTRS + ("all",)}
        d["steady"] = float(np.mean([r["steady"] for r in sel]))
        d["n"] = len(sel)
        return d
    out = {"seen": share(lambda f: held_out(f) is None),
           "held_out": {name: share(lambda f, n=name: held_out(f) == n) for name in HELD_OUT},
           "correct": "".join("1" if r["all"] else "0" for r in rows),
           "motions_read": [r["read_motion"] for r in rows]}
    return out


# ---- the corpus --------------------------------------------------------------------------

@dataclass
class VideoManifest:
    """What a video corpus holds: one description and one seed per clip (pixels on demand)."""
    size: int
    frames: int
    facts: list[dict]
    seeds: list[int]
    captions: list[str] = field(default_factory=list)
    built: str = ""
    kind: str = "videos"          # last key: vision.image.manifest_kind reads the file's tail

    @property
    def n_images(self) -> int:
        return len(self.facts)

    @classmethod
    def load(cls, path: str | Path) -> VideoManifest:
        return cls(**json.loads(Path(path).read_text()))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__))

    def clip(self, i: int) -> np.ndarray:
        if self.facts[i].get("motion") in ("bounce", "collide"):   # G5b/G5c: bounce.py's physics
            from .bounce import render_bounce
            return render_bounce(self.facts[i], self.seeds[i], self.size)
        return render_clip(self.facts[i], self.seeds[i], self.size)


def videos_corpus(out_dir: str | Path, *, n_clips: int = 48000, seed: int = 0,
                  progress=print) -> VideoManifest:
    """`n_clips` descriptions and seeds, skipping every held-out combination."""
    rng = np.random.default_rng(seed)
    facts, seeds, i = [], [], 0
    while len(facts) < n_clips:
        f = random_fact(rng)
        i += 1
        if held_out(f):
            continue
        facts.append(f)
        seeds.append(seed * 1_000_003 + i)
    man = VideoManifest(size=IMAGE_SIZE, frames=FRAMES, facts=facts, seeds=seeds,
                        captions=[caption_of(f) for f in facts],
                        built=time.strftime("%Y-%m-%d %H:%M:%S"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man.save(out / "manifest.json")
    if progress:
        progress(f"{n_clips:,} clips of {FRAMES} frames at {IMAGE_SIZE}x{IMAGE_SIZE}, holding out "
                 f"{' and '.join(HELD_OUT)} -> {out}/manifest.json (pixels rendered on demand)")
    return man


def is_video_corpus(corpus: str | Path) -> bool:
    m = Path(corpus) / "manifest.json"
    try:
        with open(m, "rb") as f:
            f.seek(max(0, m.stat().st_size - 100))
            return '"kind": "videos"' in f.read().decode(errors="ignore")
    except OSError:
        return False


# ---- latents -----------------------------------------------------------------------------

@torch.no_grad()
def encode_video_latents(coder_path: str | Path, corpus: str | Path, out_dir: str | Path, *,
                         device: str = "cpu", batch: int = 64, val_frac: float = 0.05,
                         progress=print) -> dict:
    """Every clip's frames through the autoencoder, one frame at a time, normalised per channel
    with statistics from the TRAINING clips only. `latents.npy` is `(N, FRAMES, C, h, w)`."""
    from ..vision.image import to_tensor
    from .latents import picture_latent
    from .train import load_coder
    coder, blob = load_coder(coder_path, device)
    man = VideoManifest.load(Path(corpus) / "manifest.json")
    n = man.n_images
    parts = []
    for i in range(0, n, batch):
        clips = np.stack([man.clip(j) for j in range(i, min(i + batch, n))])      # (b, T, H, W, 3)
        b, T = clips.shape[:2]
        x = torch.from_numpy(to_tensor(clips.reshape(b * T, *clips.shape[2:]))).to(device)
        z = picture_latent(coder, x).float().cpu()
        parts.append(z.reshape(b, T, *z.shape[1:]))
        if progress and (i // batch) % 100 == 0:
            progress(f"  {min(i + batch, n):,}/{n:,} clips")
    q = torch.cat(parts)                                     # (N, T, C, h, w)
    n_train = n - max(1, int(n * val_frac))
    mean = q[:n_train].mean(dim=(0, 1, 3, 4))
    std = q[:n_train].std(dim=(0, 1, 3, 4)).clamp_min(1e-4)
    z = (q - mean[None, None, :, None, None]) / std[None, None, :, None, None]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "latents.npy", z.numpy().astype(np.float16))
    meta = {"tokenizer": str(coder_path), "tokenizer_step": int(blob.get("step", -1)),
            "shape": list(q.shape[1:]), "mean": mean.tolist(), "std": std.tolist(),
            "corpus": str(corpus), "n": n, "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    if progress:
        progress(f"{n:,} clip latents {tuple(q.shape[1:])} -> {out}/latents.npy "
                 f"({(out / 'latents.npy').stat().st_size / 1e6:.0f} MB)")
    return meta


class VideoLatentDataset:
    """Normalised clip latents and their facts, split by index (the last `val_frac` are val),
    with the same interface as `latents.LatentDataset`."""

    def __init__(self, path: str | Path, *, split: str = "train", val_frac: float = 0.05,
                 seed: int | None = None):
        d = Path(path)
        self.meta = json.loads((d / "meta.json").read_text())
        self.z = np.load(d / "latents.npy", mmap_mode="r")
        self.manifest = VideoManifest.load(Path(self.meta["corpus"]) / "manifest.json")
        if self.manifest.n_images != len(self.z):
            raise ValueError(f"{d}: {len(self.z)} latents for {self.manifest.n_images} clips; "
                             "re-run `pictures video-latents`")
        n_val = max(1, int(len(self.z) * val_frac))
        self.index = (list(range(len(self.z) - n_val, len(self.z))) if split == "val"
                      else list(range(len(self.z) - n_val)))
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.index)

    def rows(self, idx) -> tuple[np.ndarray, list[str]]:
        idx = [int(i) for i in idx]
        return (np.asarray(self.z[idx], dtype=np.float32),
                [self.manifest.captions[i] for i in idx])

    def batch(self, batch_size: int) -> tuple[np.ndarray, list[str]]:
        picks = self.rng.choice(self.index, size=batch_size)
        self.last_picks = picks
        return (np.asarray(self.z[picks], dtype=np.float32),
                [self.manifest.captions[int(i)] for i in picks])


def phrased(facts: list[dict], rng=None, offset: int = 0) -> list[str]:
    """Each fact in one of the TRAINING phrasings: at random with `rng`, else cycling (val).
    A bouncing clip (G5b) is said in bounce.py's phrasings."""
    from . import bounce
    out = []
    for i, f in enumerate(facts):
        said = bounce.TRAIN if f.get("motion") in ("bounce", "collide") else TRAIN
        names = list(said)
        name = names[int(rng.integers(len(names)))] if rng is not None else names[(offset + i) % len(names)]
        out.append(said[name](f))
    return out


# ---- looking at clips --------------------------------------------------------------------

def strip(clips: np.ndarray, scale: int = 1) -> np.ndarray:
    """`(n, T, H, W, 3)` -> one picture: a row per clip, its frames left to right."""
    n, T, H, W, _ = clips.shape
    pad = 2
    out = np.full((n * (H + pad) - pad, T * (W + pad) - pad, 3), 255, dtype=np.uint8)
    for i in range(n):
        for t in range(T):
            out[i * (H + pad): i * (H + pad) + H, t * (W + pad): t * (W + pad) + W] = clips[i, t]
    return out.repeat(scale, 0).repeat(scale, 1) if scale > 1 else out


def write_gif(path: str | Path, clips: np.ndarray, *, cols: int = 8, scale: int = 2,
              ms: int = 150) -> None:
    """Several clips playing side by side in one looping GIF (`cols` to a row)."""
    from PIL import Image
    n, T, H, W, _ = clips.shape
    rows = (n + cols - 1) // cols
    pad = 2
    frames = []
    for t in range(T):
        canvas = np.full((rows * (H + pad) - pad, cols * (W + pad) - pad, 3), 255, dtype=np.uint8)
        for i in range(n):
            r, c = divmod(i, cols)
            canvas[r * (H + pad): r * (H + pad) + H, c * (W + pad): c * (W + pad) + W] = clips[i, t]
        frames.append(Image.fromarray(canvas.repeat(scale, 0).repeat(scale, 1)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0)


# ---- reports -----------------------------------------------------------------------------

@torch.no_grad()
def through(coder, clips: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Clips through an autoencoder and back, frame by frame: the best a drawing in its latent
    can be (the ceiling row of a report)."""
    from ..vision.image import from_tensor, to_tensor
    from .latents import decode_latent, picture_latent
    n, T = clips.shape[:2]
    x = torch.from_numpy(to_tensor(clips.reshape(n * T, *clips.shape[2:]))).to(device)
    y = decode_latent(coder, picture_latent(coder, x)).float().clamp(-1, 1)
    return from_tensor(y.cpu().numpy()).reshape(clips.shape)


def report(model, tokenizer, *, k: int = 8, guidance: float = 1.0, steps: int | None = None,
           seed: int = 0, phrasing: str = "canonical", device: str = "cpu",
           batch: int = 32) -> tuple[dict, np.ndarray]:
    """Draw every one of the 180 facts `k` times (seeded) and judge every clip. Returns the
    report and the clips, `(180 * k, T, H, W, 3)`, in fact order."""
    from .flow import draw
    facts = all_facts()
    caps = [phrase(f, phrasing) for f in facts]
    t0 = time.time()
    clips = draw(model, [c for c in caps for _ in range(k)], guidance=guidance, steps=steps,
                 seed=seed, device=device, tokenizer=tokenizer, batch=batch)
    r = judge_clips(facts, clips, k)
    per = []
    for i, f in enumerate(facts):
        ok = r["correct"][i * k:(i + 1) * k]
        per.append({"caption": caps[i], "fact": f, "held_out": held_out(f),
                    "all": ok.count("1") / k,
                    "motions": r["motions_read"][i * k:(i + 1) * k]})
    out = {"captions": caps, "facts": facts, "k": k, "guidance": guidance, "steps": steps,
           "seed": seed, "phrasing": phrasing, "seen": r["seen"], "held_out": r["held_out"],
           "correct": r["correct"], "per_caption": per, "seconds": round(time.time() - t0, 1)}
    return out, clips


def gallery(clips: np.ndarray, rep: dict, stem: Path) -> list[str]:
    """Three files beside the report: a looping GIF of one clip per seen fact (a spread of
    48), one of every held-out fact, and a still strip of the first twelve held-out clips."""
    from ..vision.image import write_png
    k, facts = rep["k"], rep["facts"]
    seen = [i for i, f in enumerate(facts) if not held_out(f)]
    held = [i for i, f in enumerate(facts) if held_out(f)]
    pick = seen[:: max(1, len(seen) // 48)][:48]
    stem.parent.mkdir(parents=True, exist_ok=True)
    write_gif(f"{stem}-seen.gif", clips[[i * k for i in pick]])
    write_gif(f"{stem}-held.gif", clips[[i * k for i in held]], cols=9)
    write_png(f"{stem}-held.png", strip(clips[[i * k for i in held[:12]]], scale=2))
    return [f"{stem.name}-seen.gif", f"{stem.name}-held.gif", f"{stem.name}-held.png"]


def groups_of(rep: dict) -> list[str]:
    """Per drawn clip, in order: "seen" or the held-out combination's name."""
    k = rep["k"]
    return [held_out(rep["facts"][i // k]) or "seen" for i in range(len(rep["correct"]))]


def compare(a: dict, b: dict, by_fact: bool = False) -> dict:
    """Two video reports paired clip by clip (same facts, k and seed), on `all`, for the seen
    facts and each held-out combination. `by_fact` pairs two phrasings of the same facts."""
    from ..eval.versus import sign_test
    same = (a["facts"] == b["facts"]) if by_fact else (a["captions"] == b["captions"])
    if not same or a["k"] != b["k"] or a.get("seed") != b.get("seed"):
        raise ValueError("the reports drew different captions, k or seed; they cannot be paired"
                         " (two phrasings of the same facts: --by-fact)")
    groups = groups_of(a)
    out = {}
    for g in ["seen", *HELD_OUT]:
        idx = [i for i, x in enumerate(groups) if x == g]
        ca, cb = [a["correct"][i] for i in idx], [b["correct"][i] for i in idx]
        b_only = sum(u == "0" and v == "1" for u, v in zip(ca, cb))
        a_only = sum(u == "1" and v == "0" for u, v in zip(ca, cb))
        out[g] = {"n": len(idx), "a": ca.count("1") / len(idx), "b": cb.count("1") / len(idx),
                  "b_only": b_only, "a_only": a_only, "p": sign_test(b_only, a_only)}
    return out
