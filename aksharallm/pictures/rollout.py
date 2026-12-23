"""G5c, find then carry forward: read where the shapes are in the given frames, then roll
those numbers forward with a learned physics, and draw from the result.

Why this exists (docs/26 § Find, then carry forward). The state head reads every frame's patch
states *averaged*, and an average keeps what is in a frame but not where: on the three given
frames, which are clean pictures, its centres are 1.3-1.6 px off (median), and the exact
simulator started from them keeps only 2-3% of colliding clips within 2 px, against 75% from
the blob centres a plain reader finds. So the two halves are built, and measured, apart:

* `ShapeReader` -- a detector over the frozen flow model's final patch states of a given frame:
  for every patch, is a shape's centre in it, and where inside it. The `count` strongest patches
  (no two neighbours) are the shapes. Position = the patch's centre plus a learned offset, so
  "where" comes from which patch fired rather than from an average.
* `Dynamics` -- an interaction network over the shapes' states (centre, velocity): every pair
  of shapes sends a message, every shape adds its messages to what it knows and predicts its
  change of velocity and a correction to its position. One call is one frame; rolled five
  times from the last given frame. Taught by the simulator's states of the training clips;
  it is told nothing of shapes, colours or walls.
* `PixelReader` (`reader_kind: pixels`, docs/26 § A sharper reader) -- the same detector over
  the given frames' PIXELS rather than the flow model's states: the states come from the
  autoencoder's latent, which itself moves a shape's centre by ~0.3 px, so no reader of them can
  be sharper than that, while blob centres read off the true frames are 0.12 px off (median).
  A small dilated CNN, one output per pixel, trained on rendered frames against the nominal
  centres (so it learns each shape's centroid offset itself).
* `carry_forward` -- reader on the given frames, a straight line fitted through the three
  readings (least squares, as `bounce.from_pixels`), dynamics from the last one.

The rolled numbers fill a `state_cond` model's state tokens (`bounce-report --state-from
rollout`), and `rollout-check` scores every combination of {truth, reader} x {exact simulator,
learned dynamics} so a miss can be put on the half that made it.

Read with: docs/26-pictures.md -- the chapter this implements; it ends with the order to read these files in.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .flow import STATE_CENTRE, STATE_SCALE, state_pixels, state_units


@dataclass
class RolloutConfig:
    name: str = "rollout-collide"
    #: the frozen flow model whose hidden states the reader reads (and that draws from the result)
    flow: str = "checkpoints/flow-collide-shapes-cond/ckpt_best.pt"
    latents: str = "data/pictures/latents-ae-shapes-collide48k"
    out_dir: str = "checkpoints/rollout-collide"
    reader_steps: int = 3000
    reader_batch: int = 64
    reader_lr: float = 1e-3
    reader_hidden: int = 256
    dynamics_steps: int = 60000
    dynamics_batch: int = 512
    dynamics_lr: float = 1e-3
    dynamics_hidden: int = 256
    #: network steps per frame, each moving the shapes 1/K of their velocity (the simulator
    #: takes 20): a bounce inside a frame is then a small local change, not one sharp jump
    dynamics_substeps: int = 1
    #: "pairs": every pair of shapes sends a free message (`Dynamics`); "contact": a pair acts
    #: only through a learned contact gate, along the line between centres, equal and
    #: opposite (`ContactDynamics`, docs/26 § A dynamics that waits for contact)
    dynamics_kind: str = "pairs"
    #: noise on the dynamics' starting state while training (the reader is not exact):
    #: px on the centres, px/frame on the velocity (None = the same as the centres)
    input_noise_px: float = 0.5
    input_noise_vel_px: float | None = None
    #: reuse a trained reader (another run's rollout.pt) and train only the dynamics
    reader_from: str | None = None
    #: "hidden": `ShapeReader` over the frozen flow model's patch states; "pixels":
    #: `PixelReader` over the given frames themselves (docs/26 § A sharper reader)
    reader_kind: str = "hidden"
    #: the pixel reader's channels and number of dilated residual blocks
    reader_width: int = 48
    reader_blocks: int = 6
    #: clips a step for the pixel reader (every frame of each is a training picture)
    reader_clips: int = 32
    #: reuse a trained dynamics (another run's rollout.pt) and train only the reader
    dynamics_from: str | None = None
    #: extra weight on the frames around a collision between two shapes (`contact_frames`:
    #: the frame before, of and after it) in the dynamics loss: each such entry counts
    #: 1 + contact_weight times. 0 = the plain loss, unchanged (docs/26 § Weighting the
    #: loss toward collisions)
    contact_weight: float = 0.0
    eval_every: int = 1000
    seed: int = 1337


@dataclass
class RolloutRunConfig:
    """The YAML's shape: one top-level `rollout:` section (how the portal tells a run's kind)."""
    rollout: RolloutConfig = field(default_factory=RolloutConfig)


# ---- the reader -------------------------------------------------------------------------

class ShapeReader(nn.Module):
    """Per patch of a frame: a logit (is a shape's centre here?) and the centre's offset from
    the patch's middle, in patches. `cell_px` = pixels per patch."""

    def __init__(self, d_model: int, grid: int, cell_px: float, hidden: int = 256):
        super().__init__()
        self.grid, self.cell_px = grid, cell_px
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3))
        r = torch.arange(grid, dtype=torch.float32)
        mid = (r * cell_px + (cell_px - 1) / 2)          # pixel index of a patch's middle
        self.register_buffer("mids", torch.stack(torch.meshgrid(mid, mid, indexing="ij"), -1)
                             .reshape(grid * grid, 2), persistent=False)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(..., grid^2, d)` -> logits `(..., grid^2)` and centres in pixels `(..., grid^2, 2)`."""
        o = self.net(hidden.float())
        off = torch.tanh(o[..., 1:]) * 0.75 * self.cell_px
        return o[..., 0], self.mids + off

    def targets(self, centres: torch.Tensor, present: torch.Tensor):
        """Nominal centres `(B, T, S, 2)` pixels + `(B, S)` -> which patch holds each shape
        `(B, T, S)` (row-major index) and the heat target `(B, T, grid^2)`."""
        rc = ((centres + 0.5) / self.cell_px).floor().clamp(0, self.grid - 1).long()
        cell = rc[..., 0] * self.grid + rc[..., 1]
        heat = torch.zeros(*cell.shape[:2], self.grid * self.grid, device=centres.device)
        pres = present[:, None, :].expand_as(cell).float()
        # add, never overwrite: an absent slot adds 0 wherever its (meaningless) cell is
        heat.scatter_add_(2, cell, pres)
        return cell, heat.clamp_(max=1.0)

    def loss(self, hidden: torch.Tensor, centres: torch.Tensor, present: torch.Tensor) -> tuple:
        """BCE on the heat map (positives weighted up: two or three of 64) + squared error of
        the centre read at each shape's own patch, in pixels."""
        logits, where = self(hidden)
        cell, heat = self.targets(centres, present)
        bce = F.binary_cross_entropy_with_logits(
            logits, heat, pos_weight=torch.tensor(float(self.grid * self.grid) / 3, device=logits.device))
        got = torch.gather(where, 2, cell[..., None].expand(*cell.shape, 2))      # (B, T, S, 2)
        m = present[:, None, :, None].float()
        pos = (((got - centres) ** 2) * m).sum() / (m.sum() * 2).clamp(min=1)
        return bce + pos / (self.cell_px ** 2) * 10, float(bce.detach()), float(pos.detach())

    @torch.no_grad()
    def read(self, hidden: torch.Tensor, counts) -> list[np.ndarray]:
        """`(B, grid^2, d)` -> per frame, the `count` shapes' centres `(n, 2)` in pixels: the
        strongest patches, none next to one already taken."""
        logits, where = self(hidden)
        out = []
        for lg, wh, n in zip(logits.cpu(), where.cpu(), counts):
            order, taken = torch.argsort(lg, descending=True).tolist(), []
            for k in order:
                r, c = divmod(k, self.grid)
                if all(max(abs(r - rr), abs(c - cc)) > 1 for rr, cc in (divmod(j, self.grid) for j in taken)):
                    taken.append(k)
                if len(taken) == n:
                    break
            out.append(wh[taken].numpy())
        return out


PIXEL_DILATIONS = (1, 2, 4, 8, 2, 1, 1, 1)


def frame_input(frames: np.ndarray) -> torch.Tensor:
    """`(..., H, W, 3)` uint8 frames -> `(N, 1, H, W)` float: the foreground mask, the same one
    the judge reads. Colour is left out on purpose: purple triangles are held out, and a reader
    that saw colour could learn that purple never comes as a triangle."""
    from .reader import foreground
    f = np.asarray(frames)
    f = f.reshape(-1, *f.shape[-3:])
    return torch.from_numpy(np.stack([foreground(x) for x in f]).astype(np.float32))[:, None]


class PixelReader(nn.Module):
    """`ShapeReader`'s job done on pixels: for every pixel, a logit (is a shape's centre
    nearest this pixel?) and the centre's offset from it, in pixels (at most 1.5).

    No downsampling: a stack of dilated 3x3 residual blocks keeps one output per pixel and
    sees about 2 x 19 px, more than a shape (radius ~5.8 px). The offset is trained at every
    pixel within 1.5 px of a centre, not only the nearest one, so whichever of them wins the
    heat map, its offset was taught."""

    kind = "pixels"

    def __init__(self, width: int = 48, blocks: int = 6, size: int = 64):
        super().__init__()
        self.width, self.blocks, self.size = width, blocks, size
        self.stem = nn.Conv2d(1, width, 3, padding=1)
        dil = [PIXEL_DILATIONS[i % len(PIXEL_DILATIONS)] for i in range(blocks)]
        self.body = nn.ModuleList(nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=d, dilation=d))
            for d in dil)
        self.head = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 3, 1))
        r = torch.arange(size, dtype=torch.float32)
        self.register_buffer("mids", torch.stack(torch.meshgrid(r, r, indexing="ij"), -1)
                             .reshape(size * size, 2), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(N, 1, H, W)` -> logits `(N, H*W)` and centres in pixels `(N, H*W, 2)`."""
        h = self.stem(x)
        for blk in self.body:
            h = h + blk(h)
        o = self.head(h).float().flatten(2).transpose(1, 2)            # (N, H*W, 3)
        return o[..., 0], self.mids + torch.tanh(o[..., 1:]) * 1.5

    def targets(self, centres: torch.Tensor, present: torch.Tensor):
        """`(N, S, 2)` pixels + `(N, S)` -> the pixel nearest each centre `(N, S)` (row-major)
        and the heat target `(N, H*W)`: one positive per shape."""
        rc = (centres + 0.5).floor().clamp(0, self.size - 1).long()
        cell = rc[..., 0] * self.size + rc[..., 1]
        heat = torch.zeros(cell.shape[0], self.size * self.size, device=centres.device)
        heat.scatter_add_(1, cell, present.float())
        return cell, heat.clamp_(max=1.0)

    def loss(self, x: torch.Tensor, centres: torch.Tensor, present: torch.Tensor) -> tuple:
        """BCE on the heat map + squared error of the centre read at every pixel within 1.5 px
        of each shape's centre (px^2, averaged over those pixels)."""
        logits, where = self(x)
        _, heat = self.targets(centres, present)
        bce = F.binary_cross_entropy_with_logits(
            logits, heat, pos_weight=torch.tensor(float(self.size) ** 2 / 30, device=logits.device))
        # (N, H*W, S): which pixels are near which shape
        d = (self.mids[None, :, None, :] - centres[:, None, :, :]).norm(dim=-1)
        near = (d <= 1.5) & present[:, None, :]
        err = ((where[:, :, None, :] - centres[:, None, :, :]) ** 2).sum(-1)
        pos = (err * near).sum() / (near.sum() * 2).clamp(min=1)
        return bce + pos * 10, float(bce.detach()), float(pos.detach())

    @torch.no_grad()
    def read(self, x: torch.Tensor, counts) -> list[np.ndarray]:
        """`(N, 1, H, W)` -> per frame, the `count` shapes' centres `(n, 2)` in pixels: the
        strongest pixels, none within 4 px of one already taken (shapes never come closer than
        a collision's contact distance, 18.5 px)."""
        logits, where = self(x)
        out = []
        for lg, wh, n in zip(logits.cpu(), where.cpu(), counts):
            order, taken = torch.argsort(lg, descending=True).tolist(), []
            for k in order:
                r, c = divmod(k, self.size)
                if all(max(abs(r - rr), abs(c - cc)) > 4 for rr, cc in (divmod(j, self.size) for j in taken)):
                    taken.append(k)
                if len(taken) == n:
                    break
            out.append(wh[taken].numpy())
        return out


def reader_shape(reader) -> dict:
    if getattr(reader, "kind", "hidden") == "pixels":
        return {"kind": "pixels", "width": reader.width, "blocks": reader.blocks, "size": reader.size}
    return {"kind": "hidden", "grid": reader.grid, "cell_px": reader.cell_px,
            "d_model": reader.net[1].in_features, "hidden": reader.net[1].out_features}


def make_reader(rs: dict):
    if rs.get("kind", "hidden") == "pixels":
        return PixelReader(rs["width"], rs["blocks"], rs["size"])
    return ShapeReader(rs["d_model"], rs["grid"], rs["cell_px"], rs["hidden"])


# ---- the physics ------------------------------------------------------------------------

class Dynamics(nn.Module):
    """One frame forward for a set of shapes, `(B, S, 4)` in `state_units` (centre, velocity)
    + `(B, S)` present, in `substeps` network steps. In each, every ordered pair sends a
    message from what each knows and how they sit; a shape adds its messages to its own state
    and predicts a change of velocity and a correction to the position, then moves 1/substeps
    of its velocity. The last layer starts at zero, so an untrained one moves every shape on
    in a straight line. `roll` reports each frame's velocity as the frame's displacement (as
    the simulator's states and the drawing's tokens hold it) and carries the shapes' own
    velocity on internally, which after a bounce inside a frame is not the same thing."""

    def __init__(self, hidden: int = 256, substeps: int = 1):
        super().__init__()
        self.substeps = substeps
        self.edge = nn.Sequential(nn.Linear(4 + 4 + 1, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.node = nn.Sequential(nn.Linear(4 + hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 4))
        nn.init.zeros_(self.node[-1].weight)
        nn.init.zeros_(self.node[-1].bias)

    def forward(self, s: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """One frame: `(B, S, 4)` -> `(B, S, 4)`, centre and the shapes' own velocity."""
        K = self.substeps
        p, v = s[..., :2], s[..., 2:]
        for _ in range(K):
            d = self._delta(torch.cat([p, v], -1), present)
            v = v + d[..., 2:]
            p = p + v / K + d[..., :2]
        return torch.where(present[..., None], torch.cat([p, v], -1), s)

    def _delta(self, s: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        B, S, _ = s.shape
        rel = s[:, None, :, :] - s[:, :, None, :]                      # [b, i, j] = s_j - s_i
        dist = rel[..., :2].norm(dim=-1, keepdim=True)
        e = self.edge(torch.cat([s[:, :, None].expand(B, S, S, 4), rel, dist], -1))
        pair = present[:, :, None] & present[:, None, :] & ~torch.eye(S, dtype=torch.bool,
                                                                       device=s.device)[None]
        msg = (e * pair[..., None].float()).sum(2)
        return self.node(torch.cat([s, msg], -1))

    def roll(self, s: torch.Tensor, present: torch.Tensor, n: int) -> torch.Tensor:
        """`n` frames forward: `(B, n, S, 4)`, each frame's centre and displacement."""
        out = []
        for _ in range(n):
            nxt = self(s, present)
            out.append(torch.cat([nxt[..., :2], nxt[..., :2] - s[..., :2]], -1))
            s = nxt
        return torch.stack(out, 1)


class ContactDynamics(Dynamics):
    """`Dynamics` with the physics' shape and none of its numbers (docs/26 § A dynamics that
    waits for contact). The breakdown showed the free pair messages bend the shapes' paths
    before they touch (0.36 px off at contact against 0.18 near walls) and push them across the
    line of centres after (0.18 px/frame). Here, per sub-step:

    * every pair `(i, j)` exchanges one learned scalar `g` along the unit line between them,
      `u = (p_i - p_j)/|p_i - p_j|`: `v_i -= g u`, `v_j += g u`. Equal and opposite, so momentum
      is kept and nothing acts across the line, whatever `g` learns. `g` reads only what is
      symmetric in the pair (distance, approach speed along `u`, relative speed), so `g_ij ==
      g_ji` and swapping two shapes swaps their outputs;
    * `g` is multiplied by a learned contact gate `sigmoid((r0 - dist) / w)`: a pair far apart
      cannot act at all. `r0` starts at 24 px and `w` at 2 px; where contact is, is learned;
    * walls stay a learned per-shape term that sees only the shape's own state (no partner);
    * both learned outputs start at zero, so an untrained one moves straight, as `Dynamics`.

    The simulator's own rule is `g = (v_i - v_j) . u` inside 18.5 px while approaching; nothing
    here is told that.

    Two bounds, added after the first run diverged at step ~13,500 (docs/26): `g` is squashed
    to at most `G_MAX` per sub-step (`G_MAX * tanh(raw / G_MAX)`; one state unit = 8 px/frame,
    more than a whole collision's exchange in one sub-step, so it limits nothing real), and the
    gate's width never falls below `W_MIN_PX`, so the gate cannot become a step whose gradient
    with respect to distance is unbounded."""

    G_MAX = 1.0                     # state units of velocity per sub-step (8 px/frame)
    W_MIN_PX = 0.5

    def __init__(self, hidden: int = 256, substeps: int = 1):
        nn.Module.__init__(self)
        self.substeps = substeps
        self.hidden = hidden
        self.pair = nn.Sequential(nn.Linear(3, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, 1))
        self.wall = nn.Sequential(nn.Linear(4, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, 4))
        for net in (self.pair, self.wall):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
        self.r0 = nn.Parameter(torch.tensor(24.0 / STATE_SCALE))            # state units
        self.log_w = nn.Parameter(torch.tensor(float(np.log(2.0 / STATE_SCALE))))

    def gate(self, dist: torch.Tensor) -> torch.Tensor:
        w = self.log_w.exp().clamp(min=self.W_MIN_PX / STATE_SCALE)
        return torch.sigmoid((self.r0 - dist) / w)

    def impulse(self, p: torch.Tensor, v: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """`(B, S, 2)`: each shape's change of velocity from its partners this sub-step."""
        S = p.shape[1]
        d = p[:, :, None] - p[:, None, :]                                   # [b, i, j] = p_i - p_j
        dist = d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        u = d / dist
        rel = v[:, :, None] - v[:, None, :]
        a = (rel * u).sum(-1, keepdim=True)                                 # symmetric in (i, j)
        raw = self.pair(torch.cat([dist, a, rel.norm(dim=-1, keepdim=True)], -1))
        g = self.G_MAX * torch.tanh(raw / self.G_MAX) * self.gate(dist)
        pair = present[:, :, None] & present[:, None, :] & ~torch.eye(S, dtype=torch.bool,
                                                                       device=p.device)[None]
        return -(g * u * pair[..., None].float()).sum(2)

    def forward(self, s: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        K = self.substeps
        p, v = s[..., :2], s[..., 2:]
        for _ in range(K):
            w = self.wall(torch.cat([p, v], -1))
            v = v + self.impulse(p, v, present) + w[..., 2:]
            p = p + v / K + w[..., :2]
        return torch.where(present[..., None], torch.cat([p, v], -1), s)


DYNAMICS = {"pairs": Dynamics, "contact": ContactDynamics}


def make_dynamics(kind: str, hidden: int, substeps: int) -> Dynamics:
    if kind not in DYNAMICS:
        raise ValueError(f"dynamics_kind {kind!r}: one of {', '.join(DYNAMICS)}")
    return DYNAMICS[kind](hidden, substeps)


def dynamics_loss(dyn: Dynamics, states: torch.Tensor, present: torch.Tensor, start: int,
                  noise: float = 0.0, gen: torch.Generator | None = None,
                  noise_vel: float | None = None, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Roll from frame `start` of the simulator's states (`state_units`, `(B, T, S, 4)`) to the
    end, against the states the simulator recorded; `noise` (units) on the starting centres
    and `noise_vel` (default the same) on its velocity. `weight` `(B, T - start - 1, S)`
    weighs each predicted (frame, shape); the mean is over the weights, so the loss keeps
    its scale and all-ones weights give exactly the unweighted loss."""
    s0 = states[:, start]
    if noise > 0 or noise_vel:
        nv = noise if noise_vel is None else noise_vel
        scale = torch.tensor([noise, noise, nv, nv], device=s0.device)
        s0 = s0 + torch.randn(s0.shape, generator=gen).to(s0.device) * scale
    pred = dyn.roll(s0, present, states.shape[1] - 1 - start)
    m = present[:, None, :, None].float().expand(-1, pred.shape[1], -1, -1)
    if weight is not None:
        m = m * weight[..., None].to(m.dtype)
    return (((pred - states[:, start + 1:]) ** 2) * m).sum() / (m.sum() * 4).clamp(min=1e-12)


# ---- carrying forward ---------------------------------------------------------------------

def _match(prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """`cur`'s rows reordered to follow `prev`'s (the cheapest pairing)."""
    best = min(itertools.permutations(range(len(cur))),
               key=lambda p: float(((cur[list(p)] - prev) ** 2).sum()))
    return cur[list(best)]


def fit_line(readings: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Centres of the same shapes in consecutive frames (any order per frame) -> the fitted
    centre in the LAST frame and the velocity (px per frame), least squares over the frames."""
    P = [readings[0]]
    for c in readings[1:]:
        P.append(_match(P[-1], c))
    P = np.stack(P)
    tt = np.arange(len(P), dtype=float)[:, None, None]
    v = ((tt - tt.mean()) * (P - P.mean(0))).sum(0) / ((tt - tt.mean()) ** 2).sum()
    return P.mean(0) + v * (len(P) - 1 - tt.mean()), v


def roll_exact(last: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    """The exact simulator from a centre and velocity: the next `n` centres `(n, k, 2)`."""
    from .bounce import trajectory
    path, _ = trajectory(last, v, frames=n + 1, collide=True)
    return path[1:]


@torch.no_grad()
def roll_learned(dyn: Dynamics, last: np.ndarray, v: np.ndarray, n: int, slots: int) -> np.ndarray:
    """The learned dynamics from a centre and velocity: `(n, k, 4)` pixels (centre, velocity)."""
    k = len(last)
    s = np.zeros((1, slots, 4), dtype=np.float32)
    s[0, :k, :2], s[0, :k, 2:] = last, v
    present = torch.zeros(1, slots, dtype=torch.bool)
    present[0, :k] = True
    dev = next(dyn.parameters()).device
    out = dyn.roll(state_units(torch.from_numpy(s)).to(dev), present.to(dev), n)
    return state_pixels(out.cpu())[0, :, :k].numpy()


def state_from(given: np.ndarray, rolled: np.ndarray, slots: int, frames: int) -> np.ndarray:
    """`(frames, slots, 4)` pixels as the report and the state tokens take them: the given
    frames' centres (velocity: their displacement) then the rolled frames."""
    c, k = len(given), given.shape[1]
    out = np.zeros((frames, slots, 4), dtype=np.float32)
    out[:c, :k, :2] = given
    out[1:c, :k, 2:] = np.diff(given, axis=0)
    out[0, :k, 2:] = out[1, :k, 2:] if c > 1 else 0
    out[c:, :k, :rolled.shape[-1]] = rolled
    if rolled.shape[-1] == 2:                     # centres only (the exact simulator)
        prev = np.concatenate([given[-1:], rolled], 0)
        out[c:, :k, 2:] = np.diff(prev, axis=0)
    return out


# ---- loading ------------------------------------------------------------------------------

def all_finite(module: nn.Module) -> bool:
    return all(bool(torch.isfinite(t).all()) for t in module.state_dict().values()
               if t.is_floating_point())


def guarded_step(params, opt, loss: torch.Tensor, max_norm: float = 1.0) -> bool:
    """One optimiser step, or none (False) when the loss or the gradient is not finite.
    Clipping limits a step's size; it does nothing for a NaN, which would otherwise reach
    every weight in one step (the first contact run trained on NaN for 46,000 steps)."""
    params = list(params)
    opt.zero_grad(set_to_none=True)
    if not bool(torch.isfinite(loss)):
        return False
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
    if not bool(torch.isfinite(norm)):
        opt.zero_grad(set_to_none=True)
        return False
    opt.step()
    return True


class BestWeights:
    """The weights with the lowest validation error seen so far (a copy on the CPU). A run that
    later diverges, or just drifts, still saves its best."""

    def __init__(self):
        self.val, self.step, self.state = float("inf"), None, None

    def offer(self, module: nn.Module, val: float, step: int) -> bool:
        if not (np.isfinite(val) and val < self.val and all_finite(module)):
            return False
        self.val, self.step = float(val), step
        self.state = {k: t.detach().to("cpu", copy=True) for k, t in module.state_dict().items()}
        return True

    def restore(self, module: nn.Module) -> bool:
        if self.state is None:
            return False
        module.load_state_dict(self.state)
        return True


def save_parts(out_dir: Path, cfg: RolloutConfig, reader: ShapeReader, dyn: Dynamics, extra: dict):
    from ..config import config_to_dict
    bad = [n for n, m in (("reader", reader), ("dynamics", dyn)) if not all_finite(m)]
    if bad:
        raise ValueError(f"refusing to save: the {' and '.join(bad)} weights are not finite")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config_to_dict(cfg), "reader": reader.state_dict(),
                "reader_shape": reader_shape(reader),
                "dynamics": dyn.state_dict(),
                "dynamics_hidden": getattr(dyn, "hidden", None) or dyn.edge[0].out_features,
                "dynamics_kind": "contact" if isinstance(dyn, ContactDynamics) else "pairs",
                "dynamics_substeps": dyn.substeps,
                **extra}, out_dir / "rollout.pt")


def load_parts(path: str | Path, device="cpu") -> tuple[ShapeReader, Dynamics, dict]:
    p = Path(path)
    if p.is_dir():
        p = p / "rollout.pt"
    blob = torch.load(p, map_location="cpu", weights_only=False)
    rs = blob["reader_shape"]
    reader = make_reader(rs)
    reader.load_state_dict(blob["reader"])
    dyn = make_dynamics(blob.get("dynamics_kind", "pairs"), blob["dynamics_hidden"],
                        blob.get("dynamics_substeps", 1))
    dyn.load_state_dict(blob["dynamics"])
    return reader.to(device).eval(), dyn.to(device).eval(), blob


@torch.no_grad()
def given_hidden(model, coder, true_clips: np.ndarray, captions: list[str], device, seed: int = 0):
    """The frozen flow model's final patch states of the GIVEN frames, read as the sampler
    first sees a clip (t = 0, the predicted frames pure noise, state tokens empty):
    `(B, given, grid^2, d)`."""
    from .bounce import context_latents
    fc = model.fc
    c = fc.context_frames
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((len(true_clips), fc.frames, fc.channels, fc.image_size, fc.image_size),
                    generator=g).to(device)
    x[:, :c] = context_latents(coder, true_clips, fc, device)
    _, hid = model(x, torch.zeros(len(x), device=device), model.condition(captions, device),
                   want_hidden=True)
    return hid[:, :c]


@torch.no_grad()
def carry_forward(model, coder, reader: ShapeReader, dyn: Dynamics, items: list[dict],
                  true_clips: np.ndarray, device, batch: int = 64) -> list[dict]:
    """Every test clip, every combination: per item a dict with `given` (the reader's centres
    in the given frames, matched across frames), and states `(frames, slots, 4)` pixels for
    `reader+learned`, `reader+exact`, `truth+learned` (truth = the simulator's own given state)."""
    from .bounce import FRAMES, clip_state, phrase
    fc = model.fc
    c, S = fc.context_frames, fc.state_slots
    out = []
    pixels = getattr(reader, "kind", "hidden") == "pixels"
    for i in range(0, len(items), batch):
        part = items[i:i + batch]
        if not pixels:
            hid = given_hidden(model, coder, true_clips[i:i + batch],
                               [phrase(it["fact"]) for it in part], device, seed=i)
        for j, it in enumerate(part):
            n = it["fact"]["count"]
            if pixels:
                # the given frames themselves, exactly as the drawing is handed them
                reads = reader.read(frame_input(true_clips[i + j, :c]).to(device), [n] * c)
            else:
                reads = [reader.read(hid[j, t][None], [n])[0] for t in range(c)]
            last, v = fit_line(reads)
            P = [reads[0]]
            for r in reads[1:]:
                P.append(_match(P[-1], r))
            given = np.stack(P)
            true_st, _ = clip_state(it["fact"], it["seed"], S)
            t_last, t_v = true_st[c - 1, :n, :2], true_st[c - 1, :n, 2:]
            out.append({
                "given": given,
                "reader+learned": state_from(given, roll_learned(dyn, last, v, FRAMES - c, S), S, FRAMES),
                "reader+exact": state_from(given, roll_exact(last, v, FRAMES - c), S, FRAMES),
                "truth+learned": state_from(true_st[:c, :n, :2],
                                            roll_learned(dyn, t_last, t_v, FRAMES - c, S), S, FRAMES),
            })
    return out


# ---- where the learned dynamics loses (docs/26 § Where the dynamics loses) -----------------
#
# Every clip is started from the simulator's own state at the last given frame, so the reader
# is out of it, and the clip's first event in the predicted frames (a collision, or for a clip
# with none a wall bounce) splits the rollout in two. Three rollouts per clip:
#   learned            -- the dynamics all the way (rollout-check's truth+learned, judged on
#                         nominal centres)
#   learned, then exact -- the dynamics up to the frame before the event, then the exact
#                         simulator from the dynamics' own centre and velocity: what the
#                         approach costs
#   exact, then learned -- the simulator up to the frame before the event, then the dynamics:
#                         what the event and everything after it cost
# and, from the last, how the dynamics handled the event itself.

ARMS = ("learned", "learned, then exact", "exact, then learned")
#: px of noise on the true centres at the frame before the event, then the exact simulator:
#: how precise any state must be there for the clip to stay within the tolerance
NUDGES = (0.1, 0.25, 0.5)


def nudged(sigma: float) -> str:
    return f"exact, nudged {sigma:g} px"


@torch.no_grad()
def learned_states(dyn: Dynamics, p: np.ndarray, v: np.ndarray, n: int, slots: int):
    """`n` frames of the dynamics from centres `p` and velocities `v` (`(k, 2)` px): centres
    `(n, k, 2)` and the network's own velocity after each frame `(n, k, 2)`, px."""
    k = len(p)
    s = np.zeros((1, slots, 4), dtype=np.float32)
    s[0, :k, :2], s[0, :k, 2:] = p, v
    present = torch.zeros(1, slots, dtype=torch.bool)
    present[0, :k] = True
    dev = next(dyn.parameters()).device
    s, present = state_units(torch.from_numpy(s)).to(dev), present.to(dev)
    out = []
    for _ in range(n):
        s = dyn(s, present)
        out.append(state_pixels(s.cpu())[0, :k].numpy())
    out = np.stack(out).astype(float)
    return out[..., :2], out[..., 2:]


def first_event(events, start: int, kind: str) -> tuple[int | None, list[tuple]]:
    """The first frame >= `start` holding an event of `kind` ("shape": a collision, "wall"),
    and the events of that frame: collisions as `(i, j)` pairs, walls as `(i, wall)`."""
    want = (lambda w: w.startswith("shape")) if kind == "shape" else (lambda w: w in
                                                                      ("top", "bottom", "left", "right"))
    ts = [t for t, _, w in events if t >= start and want(w)]
    if not ts:
        return None, []
    te = min(ts)
    at = [(i, w) for t, i, w in events if t == te and want(w)]
    if kind == "wall":
        return te, at
    return te, [(at[k][0], at[k + 1][0]) for k in range(0, len(at) - 1, 2)]   # appended in pairs


def _normal(kind: str, ev: tuple, path: np.ndarray, te: int) -> list[tuple[int, np.ndarray]]:
    """Per shape in the event: the unit normal the bounce acts along -- the line between the
    two centres in the event's frame, or the wall's axis."""
    if kind == "wall":
        i, w = ev
        return [(i, np.array([1.0, 0.0]) if w in ("top", "bottom") else np.array([0.0, 1.0]))]
    i, j = ev
    d = path[te, i] - path[te, j]
    u = d / max(float(np.hypot(*d)), 1e-9)
    return [(i, u), (j, -u)]


def breakdown_clip(dyn: Dynamics, p0: np.ndarray, v0: np.ndarray, given: int, slots: int,
                   tol: float = 2.0, seed: int = 0) -> dict:
    """One clip: its kind ("colliding", "wall only", "quiet"), each arm's verdict (every shape
    within `tol` px of the simulator in every predicted frame, shapes matched by identity) and
    worst error, and for an event clip the per-shape detail of the event as the "exact, then
    learned" arm met it."""
    from .bounce import collide_states
    path, vel, events = collide_states(p0, v0)
    F, c = len(path), given
    te, evs = first_event(events, c, "shape")
    kind = "colliding"
    if te is None:
        te, evs = first_event(events, c, "wall")
        kind = "wall only" if te is not None else "quiet"
    lp, lv = learned_states(dyn, path[c - 1], vel[c - 1], F - c, slots)
    arms = {"learned": lp}
    if te is not None:
        r = te - 1                                               # restart: the frame before
        pre = lp[: r - c + 1]                                    # learned frames c..r
        if r >= c:
            ep, _, _ = collide_states(lp[r - c], lv[r - c], frames=F - r)
            arms["learned, then exact"] = np.concatenate([pre, ep[1:]])
        else:                                                    # the event is in frame c itself
            arms["learned, then exact"] = path[c:]
        cp, cv = learned_states(dyn, path[r], vel[r], F - 1 - r, slots)
        arms["exact, then learned"] = np.concatenate([path[c:r + 1], cp])
        rng = np.random.default_rng(seed)
        for sg in NUDGES:
            np_, _, _ = collide_states(path[r] + rng.normal(0.0, sg, path[r].shape), vel[r],
                                       frames=F - r)
            arms[nudged(sg)] = np.concatenate([path[c:r + 1], np_[1:]])
    out = {"kind": kind, "event_frame": te, "arms": {}}
    for a, P in arms.items():
        err = np.sqrt(((P - path[c:]) ** 2).sum(-1)).max(-1)     # (frames,) worst shape
        out["arms"][a] = {"ok": bool(err.max() <= tol), "worst": float(err.max()),
                          "per_frame": err.tolist()}
    if te is None:
        return out
    after = np.sqrt(((cp - path[r + 1:]) ** 2).sum(-1)).max(-1)
    out["after_px"] = after.tolist()
    if r >= c:                                                   # how far off the approach was
        out["approach_px"] = out["arms"]["learned"]["per_frame"][r - c]                             # frames te, te+1, ... from the event
    shapes = []
    for ev in evs:
        for i, u in _normal("wall" if kind == "wall only" else "shape", ev, path, te):
            vt, vl = vel[te, i], cv[0, i]
            e = vl - vt
            dv_true = vel[te, i] - vel[te - 1, i]
            turned = [float((cv[k, i] - vel[te - 1, i]) @ dv_true / max(dv_true @ dv_true, 1e-9))
                      for k in range(min(2, len(cv)))]
            ang = float(np.degrees(np.arctan2(vt[0] * vl[1] - vt[1] * vl[0], vt @ vl)))
            shapes.append({"along": float(e @ u), "across": float(e @ np.array([-u[1], u[0]])),
                           "speed": float(np.hypot(*vl) - np.hypot(*vt)), "angle": abs(ang),
                           "turned": turned, "true_change": float(np.hypot(*dv_true))})
    out["event"] = shapes
    return out


def _turn_class(turned: list[float]) -> str:
    if turned and turned[0] >= 0.5:
        return "in the event's frame"
    if len(turned) > 1 and turned[1] >= 0.5:
        return "a frame late"
    return "not within two frames"


def dynamics_breakdown(dyn: Dynamics, items: list[dict], given: int, slots: int,
                       tol: float = 2.0) -> dict:
    """`breakdown_clip` over every item, summarised by kind of clip."""
    from .bounce import start_state
    clips = [breakdown_clip(dyn, *start_state(it["fact"]["count"], it["seed"]), given, slots, tol,
                            seed=it["seed"]) for it in items]
    rows = {}
    for kind in ("colliding", "wall only", "quiet"):
        cs = [c for c in clips if c["kind"] == kind]
        if not cs:
            continue
        row = {"n": len(cs)}
        for a in ARMS + tuple(nudged(sg) for sg in NUDGES):
            got = [c["arms"][a]["ok"] for c in cs if a in c["arms"]]
            if got:
                row[a] = float(np.mean(got))
        ev = [s for c in cs for s in c.get("event", [])]
        if ev:
            med = lambda k: float(np.median([abs(s[k]) for s in ev]))
            cls = [_turn_class(s["turned"]) for s in ev]
            row["event"] = {
                "shapes": len(ev), "true_change_px": float(np.median([s["true_change"] for s in ev])),
                "along_px": med("along"), "across_px": med("across"), "speed_px": med("speed"),
                "speed_signed_px": float(np.median([s["speed"] for s in ev])), "angle_deg": med("angle"),
                "turned_median": float(np.median([s["turned"][0] for s in ev])),
                "turns": {k: cls.count(k) / len(cls) for k in
                          ("in the event's frame", "a frame late", "not within two frames")}}
            L = max(len(c["after_px"]) for c in cs)
            ap = [c["approach_px"] for c in cs if "approach_px" in c]
            if ap:
                row["approach_px"] = {"median": float(np.median(ap)), "p90": float(np.percentile(ap, 90))}
            row["after_px"] = [float(np.median([c["after_px"][k] for c in cs if len(c["after_px"]) > k]))
                               for k in range(L)]
        rows[kind] = row
    return {"tol": tol, "given": given, "rows": rows,
            "clips": [{k: c[k] for k in ("kind", "event_frame")} |
                      {"ok": {a: c["arms"][a]["ok"] for a in c["arms"]}} for c in clips]}


__all__ = ["RolloutConfig", "ShapeReader", "PixelReader", "frame_input", "Dynamics", "dynamics_loss", "fit_line", "roll_exact",
           "roll_learned", "state_from", "carry_forward", "given_hidden", "load_parts",
           "save_parts", "learned_states", "first_event", "breakdown_clip", "dynamics_breakdown",
           "ARMS", "NUDGES", "ContactDynamics", "make_dynamics", "DYNAMICS", "nudged", "STATE_CENTRE", "STATE_SCALE"]
