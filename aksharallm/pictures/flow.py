"""G2: drawing a picture by flow matching, in pixels, with a diffusion transformer.

G1 wrote a picture one code at a time. G2 starts from pure noise and moves the WHOLE picture
towards a drawing in a few dozen small steps, steered by the caption at every one. That is how
Stable Diffusion 3, Flux and the Veo/Sora family generate, and the training rule is short:

    x0 ~ N(0, I)                      noise
    x1                                a training picture, in [-1, 1]
    x_t = (1 - t) * x0 + t * x1       a straight line from noise (t = 0) to picture (t = 1)
    the model predicts v = x1 - x0    the direction along that line (its "velocity")
    loss = || model(x_t, t, caption) - (x1 - x0) ||^2

Drawing is then an ODE: start at noise, take `steps` Euler steps of size 1/steps along the
predicted velocity, and arrive at a picture. This is **rectified flow** / flow matching. It
needs no noise schedule tables (DDPM's betas and alphas), and its paths are straight, which is
why it samples in tens of steps rather than a thousand.

**The model is the same transformer a third time** (`model/transformer.py`, unchanged):

```
picture 64x64x3 -> 16x16 patches of 4x4x3 -> linear -> + (row, column) embedding
[time token] [count word] [colour word] [shape word] [256 patch tokens]   (inputs_embeds)
    -> Transformer(causal=False) -> hidden states of the 256 patches -> linear -> velocity
```

`causal: false` is the key masked diffusion added (docs/20): every patch sees every other
patch and the caption, because the whole picture is denoised at once. The caption and the time
step enter **in context**, as four extra tokens, and the time embedding is also added to every
patch (cheap insurance that each patch knows how noisy it is). DiT's adaLN-Zero would need a
new block; in-context conditioning needs none, which is the point of this repo's seams.

Guidance is the same line as G1's, applied to velocities instead of logits:
`v = v_uncond + w * (v_cond - v_uncond)`.

**G3 is this file too**, with `space: latent`: the same model draws the tokenizer's normalised
8x8x64 latent (`patch: 1`, `channels: 64`, so 64 tokens instead of 256) and `draw` hands the
result to the tokenizer's decoder (`latents.py`). Nothing else changes, which is the point:
latent diffusion is pixel diffusion in a smaller space.

**G5 (video) is this file a third time**, with `frames: 8`: the model draws `(frames, C, h, w)`
at once, every frame's patches in one sequence (8 x 64 = 512 tokens), so attention runs across
space AND time, as in Sora and Veo's space-time transformers. The only new parameter is a frame
embedding added to each frame's patches. RoPE already gives every token its place in the
flattened sequence, which a trained model could in principle decode into frame and cell, but
the frame embedding says which frame outright, as the row and column embeddings say where
(`tests/test_video.py`). The decoder paints each frame separately (`video.py`).

Read with: docs/26-pictures.md -- the chapter this implements; it ends with the order to read
these files in.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..config import ModelConfig
from ..model.transformer import Transformer
from .codes import CAPTION_LEN, NULL, WORD0, WORDS, word_ids


@dataclass
class FlowConfig:
    image_size: int = 64
    patch: int = 4
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    dropout: float = 0.0
    #: Share of training captions replaced by NULL (for guidance).
    cfg_drop: float = 0.1
    #: Euler steps when drawing. Straight paths: tens, not a thousand.
    sample_steps: int = 50
    #: The tokenizer used only to SCORE drawings (copies, variety), never to make them.
    tokenizer: str = "checkpoints/imgtok-shapes/ckpt_best.pt"
    books: int = 2
    #: "pixels" (G2) or "latent" (G3: the tokenizer's normalised 8x8x64 latent; the tokenizer
    #: above then also DECODES every drawing, so it must be the one that wrote the latents).
    space: str = "pixels"
    #: Channels of what is being drawn: 3 for pixels, the tokenizer's latent_dim for latents.
    channels: int = 3
    #: G3: re-quantize a drawn latent onto the codebooks before decoding.
    snap: bool = False
    #: The VQ tokenizer used to SCORE drawings (copies, variety) when `tokenizer` is a
    #: continuous autoencoder, which has no codes to compare. None = `tokenizer`.
    score_tokenizer: str | None = None
    #: G3: the per-channel statistics the latents were normalised with (latents.py). Saved in
    #: the config so a checkpoint can always map its drawings back.
    latent_mean: list | None = None
    latent_std: list | None = None
    #: G4a: read the caption with this FROZEN text model (a checkpoint) instead of the three
    #: word tokens. None = the three words (G1–G3). Its tokenizer and how many of its tokens
    #: to keep; `text_dim` is filled in from the model when it is loaded.
    text: str | None = None
    text_tokenizer: str | None = None
    text_len: int = 16
    text_dim: int = 0
    #: G4c: where the frozen text model runs ("cpu", or "auto" for the card) and how many
    #: captions' vectors it keeps (0 = all)
    text_device: str = "cpu"
    text_cache: int = 0
    #: G5: frames in a clip (1 = a still picture, as G2-G4). Every frame's patches go in one
    #: sequence, with a frame embedding.
    frames: int = 1
    #: G5b: the first `context_frames` of a clip are GIVEN (clean, the real frames) and only the
    #: rest is drawn and trained on: prediction rather than generation. 0 = draw every frame.
    context_frames: int = 0
    #: G5c state head: weight of an extra loss in which a small head reads every frame's hidden
    #: states and regresses each shape's centre and velocity there (`state_loss`). 0 = no head
    #: at all, so every earlier checkpoint loads unchanged. The picture is still drawn by the
    #: flow alone; the head only asks the shared transformer to carry the physics explicitly.
    state_weight: float = 0.0
    #: how many shape slots the head has (the most shapes a clip holds)
    state_slots: int = 3
    #: G5c, second try: the share of each batch whose predicted frames are given at t = 0 (pure
    #: noise, nothing of the answer in them) and the ONLY rows the state loss is computed on; the
    #: sampler then reads the head at its first step, where the same holds. 0 = the first design
    #: (every row, any t, read halfway), which learned to read the half-noised frames instead of
    #: predicting them (docs/26 § A state head).
    state_t0: float = 0.0
    #: G5c, drawing from the numbers: every predicted frame also gets one token per shape slot
    #: holding that shape's centre and velocity there (`FlowModel.cond_in`), and the sampler
    #: fills them from the model's own head, read once at t = 0, so the picture is drawn from
    #: the state the model predicted. Training feeds the simulator's state with noise added
    #: (`state_cond_noise` px on centres, half that on velocities, so the drawing does not
    #: trust it blindly) and leaves the tokens empty on `state_cond_drop` of the rows and on
    #: every head row (whose answer must not be handed to it). Needs `state_t0` > 0.
    state_cond: bool = False
    state_cond_noise: float = 1.5
    state_cond_drop: float = 0.1

    @property
    def grid(self) -> int:
        return self.image_size // self.patch

    @property
    def patch_dim(self) -> int:
        return self.channels * self.patch * self.patch


def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """`(B, C, H, W)` -> `(B, (H/p)*(W/p), C*p*p)`, rows of patches in raster order."""
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(B, (H // p) * (W // p), C * p * p)


def unpatchify(t: torch.Tensor, p: int, size: int, channels: int = 3) -> torch.Tensor:
    B, N, D = t.shape
    g = size // p
    x = t.reshape(B, g, g, channels, p, p).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, channels, size, size)


def time_features(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal features of t in [0, 1] (scaled by 1000, as diffusion models do)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    a = 1000.0 * t[:, None].float() * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=-1)


class FlowModel(nn.Module):
    """Velocity predictor: (noisy picture, t, caption words) -> velocity, all pixels at once."""

    def __init__(self, fc: FlowConfig):
        super().__init__()
        self.fc = fc
        d = fc.d_model
        self.n_cap = fc.text_len if fc.text else CAPTION_LEN
        n_tokens = 1 + self.n_cap + fc.frames * fc.grid * fc.grid
        self.n_cond = ((fc.frames - fc.context_frames) * fc.state_slots
                       if getattr(fc, "state_cond", False) else 0)
        n_tokens += self.n_cond
        self.cfg = ModelConfig(vocab_size=1, d_model=d, n_layers=fc.n_layers,
                               n_heads=fc.n_heads, dropout=fc.dropout, causal=False, embeds_only=True,
                               max_seq_len=n_tokens)
        self.lm = Transformer(self.cfg)
        self.patch_in = nn.Linear(fc.patch_dim, d)
        self.row_emb = nn.Embedding(fc.grid, d)
        self.col_emb = nn.Embedding(fc.grid, d)
        self.word_emb = nn.Embedding(WORD0 + len(WORDS), d)       # ids as in codes.py
        self.slot_emb = nn.Embedding(self.n_cap, d)                # caption position
        # G4a: the frozen text model's vectors, projected to this width. The encoder itself is
        # not a submodule (it is frozen and never saved here): `attach_text` hands it over.
        self.text_proj = nn.Linear(fc.text_dim, d) if fc.text else None
        self._text = []
        # G5: which frame a patch belongs to. Only built for clips, so every still checkpoint
        # loads exactly as before.
        self.frame_emb = nn.Embedding(fc.frames, d) if fc.frames > 1 else None
        if self.frame_emb is not None:
            nn.init.normal_(self.frame_emb.weight, std=0.02)
        # G5b: whether a frame is given or drawn. Only built for prediction models.
        self.given_emb = nn.Embedding(2, d) if fc.context_frames > 0 else None
        if self.given_emb is not None:
            nn.init.normal_(self.given_emb.weight, std=0.02)
        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.out = nn.Linear(d, fc.patch_dim)
        # G5c: the state head. Only built when it is trained, so every other checkpoint's
        # state dict is exactly what it was.
        self.state_head = (nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(),
                                         nn.Linear(d, fc.state_slots * STATE_DIM))
                           if fc.state_weight > 0 else None)
        # G5c, drawing from the numbers: one token per predicted frame and shape slot. The same
        # little network reads every slot (no slot embedding), so the tokens are a set and the
        # head's arbitrary slot order cannot matter; an empty slot is one learned vector.
        if self.n_cond:
            self.cond_in = nn.Sequential(nn.Linear(STATE_DIM, d), nn.SiLU(), nn.Linear(d, d))
            self.cond_empty = nn.Parameter(torch.randn(d) * 0.02)
        for e in (self.row_emb, self.col_emb, self.word_emb, self.slot_emb):
            nn.init.normal_(e.weight, std=0.02)
        nn.init.zeros_(self.out.weight)          # start by predicting zero velocity
        nn.init.zeros_(self.out.bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, words: torch.Tensor,
                want_state: bool = False, cond: tuple | None = None, want_hidden: bool = False):
        """The velocity; with `want_state` (a model with a state head, clips only) also
        `(B, T, slots, 4)` from the head: each frame's patch states averaged, then read out as
        every slot's centre and velocity in `state_units`. A `state_cond` model also takes
        `cond` = `(state, present)`: `(B, P, slots, 4)` in `state_units` for the P predicted
        frames and `(B, P, slots)` bool; None = every slot empty. `want_hidden` (clips only)
        returns `(velocity, hidden)` with every frame's final patch states `(B, T, grid^2, d)`,
        row by row: what `rollout.ShapeReader` reads the given frames' shapes from."""
        fc = self.fc
        g = torch.arange(fc.grid, device=x_t.device)
        pos = (self.row_emb(g)[:, None] + self.col_emb(g)[None]).reshape(fc.grid * fc.grid, -1)
        te = self.time_mlp(time_features(t, fc.d_model))                    # (B, d)
        clip = x_t.dim() == 5                                                # (B, T, C, H, W)
        if clip:
            B, T = x_t.shape[:2]
            x_t = x_t.reshape(B * T, *x_t.shape[2:])
            n = fc.grid * fc.grid
            patches = self.patch_in(patchify(x_t, fc.patch)).reshape(B, T, n, -1)
            frame = self.frame_emb(torch.arange(T, device=patches.device))
            if self.given_emb is not None:
                frame = frame + self.given_emb(
                    (torch.arange(T, device=patches.device) < fc.context_frames).long())
            patches = (patches + pos[None, None] + frame[None, :, None]).reshape(B, T * n, -1)
            patches = patches + te[:, None]
        else:
            patches = self.patch_in(patchify(x_t, fc.patch)) + pos[None] + te[:, None]
        if self.text_proj is not None:      # (B, text_len, text_dim) vectors from text.py
            cap = self.text_proj(words.to(patches.dtype)) + self.slot_emb.weight[None]
        else:                               # (B, 3) word ids
            cap = self.word_emb(words) + self.slot_emb.weight[None]
        parts = [te[:, None], cap, patches]
        if self.n_cond:
            parts.append(self.cond_tokens(cond, patches.shape[0], patches.device, patches.dtype))
        elif cond is not None:
            raise ValueError("this model takes no state tokens (flow.state_cond is off)")
        seq = torch.cat(parts, dim=1)
        h, _ = self.lm(None, inputs_embeds=seq, return_hidden=True)
        end = h.shape[1] - self.n_cond               # the state tokens sit after the patches
        v = self.out(h[:, 1 + self.n_cap:end])
        if clip:
            st = None
            if want_hidden:
                hid = h[:, 1 + self.n_cap:end].reshape(B, T, fc.grid * fc.grid, -1)
                v = unpatchify(v.reshape(B * T, fc.grid * fc.grid, -1), fc.patch, fc.image_size,
                               fc.channels)
                return v.reshape(B, T, *v.shape[1:]), hid
            if want_state:
                if self.state_head is None:
                    raise ValueError("this model has no state head (flow.state_weight is 0)")
                per_frame = h[:, 1 + self.n_cap:end].reshape(B, T, fc.grid * fc.grid, -1).mean(2)
                st = self.state_head(per_frame).reshape(B, T, fc.state_slots, STATE_DIM)
            v = unpatchify(v.reshape(B * T, fc.grid * fc.grid, -1), fc.patch, fc.image_size,
                           fc.channels)
            v = v.reshape(B, T, *v.shape[1:])
            return (v, st) if want_state else v
        return unpatchify(v, fc.patch, fc.image_size, fc.channels)

    def cond_tokens(self, cond, B: int, device, dtype) -> torch.Tensor:
        """`(B, P * slots, d)`: each predicted frame's slots, read by `cond_in` where a shape is
        present and `cond_empty` where not, plus that frame's embedding."""
        fc = self.fc
        P, S = fc.frames - fc.context_frames, fc.state_slots
        empty = self.cond_empty.to(dtype).expand(B, P, S, -1)
        if cond is None:
            tok = empty
        else:
            st, present = cond
            st = st.to(device)
            tok = torch.where(present.to(device)[..., None],
                              self.cond_in(st.to(self.cond_in[0].weight.dtype)).to(dtype), empty)
        frame = self.frame_emb(torch.arange(fc.context_frames, fc.frames, device=device))
        return (tok + frame[None, :, None].to(dtype)).reshape(B, P * S, -1)

    def attach_text(self, encoder) -> None:
        self._text = [encoder]

    def condition(self, captions: list[str], device="cpu") -> torch.Tensor:
        """Captions -> what `forward` takes as `words`: ids for G1–G3's three words, the frozen
        text model's vectors for G4a."""
        if self.text_proj is None:
            return torch.tensor([word_ids(c) for c in captions], dtype=torch.long, device=device)
        if not self._text:
            raise ValueError("a G4a model needs its text encoder attached (attach_text)")
        return self._text[0].encode(captions).to(device)

    def null_condition(self, cond: torch.Tensor) -> torch.Tensor:
        """The empty caption guidance subtracts: NULL ids, or all-zero text vectors."""
        return torch.zeros_like(cond) if self.text_proj is not None else torch.full_like(cond, NULL)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


#: what the state head reads out per shape and frame: centre (row, col) and velocity (the
#: displacement since the previous frame), all in `state_units`
STATE_DIM = 4
#: the image's centre and the scale the state is expressed in, in pixels: a centre of 32 reads
#: 0, one 8 px right of it reads (0, 1); a velocity of 8 px a frame reads 1
STATE_CENTRE = 32.0
STATE_SCALE = 8.0


def state_units(state: torch.Tensor) -> torch.Tensor:
    """Pixels (centre row, col, velocity row, col) -> what the head regresses."""
    out = state.clone()
    out[..., :2] = (out[..., :2] - STATE_CENTRE) / STATE_SCALE
    out[..., 2:] = out[..., 2:] / STATE_SCALE
    return out


def state_pixels(units: torch.Tensor) -> torch.Tensor:
    """The inverse of `state_units`."""
    out = units.clone()
    out[..., :2] = out[..., :2] * STATE_SCALE + STATE_CENTRE
    out[..., 2:] = out[..., 2:] * STATE_SCALE
    return out


#: read k > 0 of the head (`head_reads`) draws its pure-noise future from a generator seeded
#: `seed + READ_SEED`, so read 0 uses the drawing's own noise and one read is the old sampler
READ_SEED = 7_919


def align_reads(reads: torch.Tensor, counts) -> torch.Tensor:
    """K readings of the head, `(K, B, T, S, D)`, averaged into one `(B, T, S, D)`. The head's
    slot order is arbitrary (its loss takes the best assignment), so two readings of the same
    clip may hold the same shape in different slots: every reading k > 0 is first matched to
    reading 0, one assignment for the whole clip (as in `state_loss`), and only among the first
    `counts[b]` slots (the ones a reader believes; an empty slot is never swapped into them).
    Matched to reading 0, never to the truth, which would leak where the answer is."""
    import itertools
    K, B, T, S, D = reads.shape
    ref = reads[0]
    n = torch.as_tensor(list(counts), device=reads.device).view(B)
    real = torch.arange(S, device=reads.device)[None] < n[:, None]          # (B, S)
    perms = list(itertools.permutations(range(S)))
    out = [ref]
    for k in range(1, K):
        r = reads[k]
        costs = []
        for p in perms:
            pt = torch.tensor(p, device=reads.device)
            c = ((((r[:, :, list(p)] - ref) ** 2).sum(-1).sum(1)) * real).sum(1)
            bad = (real & (pt[None] >= n[:, None])).any(1)                    # real <- empty
            costs.append(torch.where(bad, torch.full_like(c, float("inf")), c))
        idx = torch.tensor(perms, device=reads.device)[torch.stack(costs, 1).argmin(1)]
        out.append(torch.gather(r, 2, idx[:, None, :, None].expand(B, T, S, D)))
    return torch.stack(out).mean(0)


def read_head(model, x: torch.Tensor, words, counts=None, reads: int = 1,
              seed: int = 0) -> torch.Tensor:
    """A `state_t0` model's head, read at t = 0 (`(B, T, S, 4)` in `state_units`). Reading 0
    sees `x` as the sampler holds it; with `reads` > 1, every further reading sees the same
    given frames with fresh pure noise in the predicted ones, and the readings are averaged
    slot by slot (`align_reads`, which needs each clip's shape count). The head answers from
    the given frames only, so the noise it sees is the only thing that differs between reads:
    averaging removes what that noise adds, as averaging several draws did for the drawings."""
    B, c = x.shape[0], model.fc.context_frames
    t = torch.zeros(B, device=x.device)
    st = model(x, t, words, want_state=True)[1].float()
    if reads <= 1:
        return st
    if counts is None:
        raise ValueError("averaging head readings needs each clip's shape count (counts=)")
    g = torch.Generator().manual_seed(seed + READ_SEED)
    all_ = [st]
    for _ in range(reads - 1):
        xk = x.clone()
        xk[:, c:] = torch.randn(xk[:, c:].shape, generator=g).to(x.device, x.dtype)
        all_.append(model(xk, t, words, want_state=True)[1].float())
    return align_reads(torch.stack(all_), counts)


def state_loss(pred: torch.Tensor, true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Squared error between the head's `(B, T, S, 4)` and the simulator's state (both in
    `state_units`), over the shapes that exist (`mask`, `(B, S)`, true for the first `count`
    slots). Shapes have no order, so every clip is scored under the assignment of true shapes
    to slots that fits best, ONE assignment for the whole clip (so a slot follows the same
    shape from frame to frame). A clip of n shapes is read from the first n slots only: an
    assignment that puts a real shape into an empty slot is not allowed, so a reader knows
    which slots to believe."""
    import itertools
    S = pred.shape[2]
    m = mask.float()
    costs = []
    for p in itertools.permutations(range(S)):
        tp, mp = true[:, :, list(p)], m[:, list(p)]
        err = ((pred.float() - tp.float()) ** 2).sum(-1).sum(1)          # (B, S)
        c = (err * m).sum(1)
        bad = ((m > 0) & (mp == 0)).any(1)                                # real slot <- no shape
        costs.append(torch.where(bad, torch.full_like(c, float("inf")), c))
    best = torch.stack(costs, 1).min(1).values                            # (B,)
    n = m.sum(1) * pred.shape[1] * pred.shape[3]
    return (best / n.clamp(min=1)).mean()


def sample_t(n: int, gen: torch.Generator | None = None, device="cpu") -> torch.Tensor:
    """Logit-normal times (Stable Diffusion 3): most training where the picture is half
    formed, which is where the decisions are, and few at the trivial ends."""
    return torch.sigmoid(torch.randn(n, generator=gen)).to(device)


def flow_loss(model: FlowModel, x1: torch.Tensor, words: torch.Tensor,
              gen: torch.Generator | None = None, state: tuple | None = None,
              parts: dict | None = None, val_cond: bool = False) -> torch.Tensor:
    """One flow-matching loss: the MSE between predicted and true velocity on the straight
    path from noise to `x1`. With `gen` the noise and times are reproducible (validation).

    G5c: with `state` = `(true, mask)` (the simulator's state in `state_units`, `(B, T, S, 4)`,
    and which slots hold a shape) and a model with a state head, the head's `state_loss` on the
    SAME forward pass is added, times `state_weight`. `parts`, if given, receives both terms
    ("flow", "state"), so a caller can log them apart and validate on the velocity alone. With
    `state_t0` > 0 the first `round(B * state_t0)` rows are put at t = 0 and only they feed the
    state loss (they still train the velocity: t = 0 is the sampler's first step).

    A `state_cond` model's state tokens get `noisy_cond` of `state`. `val_cond` is its
    validation pass: the velocity alone, every row at its own t, tokens holding the exact
    simulator state (no noise, none emptied), no state loss."""
    B = x1.shape[0]
    x0 = torch.randn(x1.shape, generator=gen).to(x1.device, x1.dtype)
    t = sample_t(B, gen, x1.device)
    head = (state is not None and getattr(model, "state_head", None) is not None
            and not val_cond)
    k = 0                       # rows the state loss reads; 0 = all of them (the first design)
    t0 = getattr(getattr(model, "fc", None), "state_t0", 0.0)
    if head and t0 > 0:
        # G5c: these rows' predicted frames are pure noise, so the head can only answer from
        # the given frames; it cannot read the answer off a half-drawn picture
        k = max(1, round(B * t0))
        t = torch.cat([torch.zeros(k, device=t.device, dtype=t.dtype), t[k:]])
    tt = t.view(B, *([1] * (x1.dim() - 1)))            # a picture (4-D) or a clip (5-D)
    x_t = (1 - tt) * x0 + tt * x1
    c = getattr(getattr(model, "fc", None), "context_frames", 0)
    if c:                       # G5b: the given frames are the real ones, and carry no loss
        x_t = torch.cat([x1[:, :c], x_t[:, c:]], dim=1)
    cond = None
    if getattr(getattr(model, "fc", None), "state_cond", False):
        if state is None:
            raise ValueError("a state_cond model trains with the simulator's state (state=)")
        cond = noisy_cond(model.fc, state, k, gen, x1.device, keep=val_cond)
    extra = {"cond": cond} if cond is not None else {}
    if head:
        v, st = model(x_t, t, words, want_state=True, **extra)
    else:
        v = model(x_t, t, words, **extra)
    err = (v.float() - (x1 - x0).float()) ** 2
    loss = (err[:, c:] if c else err).mean()
    if parts is not None:
        parts["flow"] = float(loss.detach())
    if head:
        rows = slice(0, k) if k else slice(None)
        sl = state_loss(st[rows], state[0][rows].to(st.device), state[1][rows].to(st.device))
        if parts is not None:
            parts["state"] = float(sl.detach())
        loss = loss + model.fc.state_weight * sl
    return loss


def noisy_cond(fc, state: tuple, k: int, gen: torch.Generator | None, device,
               keep: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """The state tokens' input for training: the simulator's state (`state_units`) of the
    predicted frames with Gaussian noise (`state_cond_noise` px on centres, half on
    velocities), present where a shape is, and EMPTY on the first `k` rows (the head's t = 0
    rows: handing them the answer would let the head copy it) and on a `state_cond_drop`
    share of the rest. `keep` = no noise and no dropping beyond the first `k` (validation)."""
    true, mask = state
    c = fc.context_frames
    st = true[:, c:].float()
    B, P, S = st.shape[:3]
    if not keep and fc.state_cond_noise > 0:
        scale = torch.tensor([1.0, 1.0, 0.5, 0.5]) * fc.state_cond_noise / STATE_SCALE
        st = st + torch.randn(st.shape, generator=gen) * scale
    present = mask.bool()[:, None, :].expand(B, P, S).clone()
    on = torch.ones(B, dtype=torch.bool)
    if not keep and fc.state_cond_drop > 0:
        on = torch.rand(B, generator=gen) >= fc.state_cond_drop
    on[:k] = False
    present &= on[:, None, None]
    return st.to(device), present.to(device)


@torch.no_grad()
def sample(model, captions: list[str], *, steps: int | None = None, guidance: float = 1.0,
           seed: int = 0, device: str = "cpu", context: torch.Tensor | None = None,
           states: list | None = None, counts: list[int] | None = None,
           given_state: tuple | None = None, head_reads: int = 1) -> torch.Tensor:
    """Captions -> `(B, 3, H, W)` pictures in [-1, 1], by Euler steps from noise. Seeded, so
    the same call draws the same pictures (what makes two settings pairable). A prediction
    model (G5b) is handed its first frames as `context` and they are held fixed throughout.

    G5c: with a `states` list and a model with a state head, the head's reading (in pixels,
    `(B, T, S, 4)`) is appended to it: at the step nearest t = 0.5 for the first design (which
    then reads back the model's own half-drawn clip), at the first step (t = 0, the predicted
    frames still pure noise) for a `state_t0` model. The drawing itself is unchanged by asking.

    A `state_cond` model draws FROM that reading: one extra pass at t = 0 with empty state
    tokens reads the head (exactly as it was trained), the first `counts[i]` slots of clip i
    are filled with it, and every step is then conditioned on them. `given_state` =
    `(state_pixels (B, T, S, 4), present (B, S))` replaces the head's reading (the truth, to
    measure how closely the drawing follows the numbers it is given).

    `head_reads` > 1 (a `state_t0` model, with `counts`): the head is read that many times at
    t = 0, each with fresh noise in the predicted frames, and the readings averaged
    (`read_head`); a `state_cond` model then draws from the average. 1 = the single reading."""
    fc = model.fc
    steps = steps or fc.sample_steps
    B = len(captions)
    words = (model.condition(captions, device) if hasattr(model, "condition") else
             torch.tensor([word_ids(c) for c in captions], dtype=torch.long, device=device))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    shape = (B, fc.channels, fc.image_size, fc.image_size)
    if fc.frames > 1:
        shape = (B, fc.frames) + shape[1:]
    x = torch.randn(shape, generator=gen).to(device)
    c = fc.context_frames
    if c:
        if context is None or context.shape[1] != c:
            raise ValueError(f"this model predicts from {c} given frames: pass them as `context`")
        context = context.to(device, x.dtype)
        x[:, :c] = context
    guide = guidance != 1.0
    null = (model.null_condition(words) if hasattr(model, "null_condition")
            else torch.full_like(words, NULL))
    # the first design reads halfway; a state_t0 model is read where it was trained, at t = 0,
    # where the predicted frames are still pure noise
    read_at = ((0 if getattr(fc, "state_t0", 0.0) > 0 else steps // 2)
               if states is not None and getattr(model, "state_head", None) is not None else -1)
    if head_reads > 1 and not (getattr(model, "state_head", None) is not None
                               and getattr(fc, "state_t0", 0.0) > 0):
        raise ValueError("head_reads > 1 needs a model whose head is read at t = 0 (state_t0)")
    extra, extra2 = {}, {}
    if head_reads > 1 and read_at == 0 and not getattr(fc, "state_cond", False):
        states.append(state_pixels(read_head(model, x, words, counts, head_reads, seed)).cpu())
        read_at = -1                          # read (and averaged) once, here
    if getattr(fc, "state_cond", False):
        c0 = fc.context_frames
        if given_state is not None:
            st = state_units(given_state[0].float())[:, c0:].to(device)
            present = given_state[1].bool()
        else:
            if counts is None:
                raise ValueError("a state_cond model needs each clip's shape count (counts=)")
            st = read_head(model, x, words, counts, head_reads, seed)
            if states is not None:
                states.append(state_pixels(st).cpu())
            st = st[:, c0:].float()
            present = torch.arange(fc.state_slots)[None] < torch.tensor(counts)[:, None]
        present = present[:, None, :].expand(B, st.shape[1], -1).to(device)
        extra = {"cond": (st, present)}
        extra2 = {"cond": (torch.cat([st, st]), torch.cat([present, present]))}
        read_at = -1                          # read once, above
    for i in range(steps):
        t = torch.full((B,), i / steps, device=device)
        ask = i == read_at
        if guide:
            v = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([words, null]),
                      **({"want_state": True} if ask else {}), **extra2)
            if ask:
                v, st = v
                states.append(state_pixels(st[:B].float()).cpu())   # the captioned half
            vc, vu = v[:B], v[B:]
            v = vu + guidance * (vc - vu)
        else:
            v = model(x, t, words, **({"want_state": True} if ask else {}), **extra)
            if ask:
                v, st = v
                states.append(state_pixels(st.float()).cpu())
        x = x + v.float() / steps
        if c:
            x[:, :c] = context
    # Pixels live in [-1, 1]; a latent has no such range, and clamping it would distort it.
    return x.clamp(-1, 1) if fc.space == "pixels" else x


@torch.no_grad()
def draw(model, captions: list[str], *, guidance: float = 1.0, steps: int | None = None,
         seed: int = 0, device: str = "cpu", batch: int = 64, tokenizer=None,
         snap: bool | None = None, context: torch.Tensor | None = None,
         states: list | None = None, counts: list[int] | None = None,
         given_state: tuple | None = None, head_reads: int = 1) -> np.ndarray:
    """Captions -> `(B, 64, 64, 3)` uint8 pictures (`(B, T, 64, 64, 3)` clips for G5). A G3 model (`space: latent`) draws a
    normalised latent, which is mapped back with the saved statistics and decoded by
    `tokenizer`'s decoder (the tokenizer that wrote the latents)."""
    from ..vision.image import from_tensor
    from .latents import decode_latent, denormalise, stats_tensors
    model.eval()
    fc = model.fc
    snap = fc.snap if snap is None else snap
    out = []
    for i in range(0, len(captions), batch):
        x = sample(model, captions[i:i + batch], steps=steps, guidance=guidance,
                   seed=seed + i, device=device,
                   context=None if context is None else context[i:i + batch], states=states,
                   counts=None if counts is None else counts[i:i + batch],
                   given_state=None if given_state is None else
                   tuple(g[i:i + batch] for g in given_state), head_reads=head_reads)
        if fc.space == "latent":
            if tokenizer is None or fc.latent_mean is None:
                raise ValueError("a latent (G3) model needs its tokenizer and saved statistics "
                                 "to turn a drawing into pixels")
            m, s = stats_tensors(fc.latent_mean, fc.latent_std, device)
            if x.dim() == 5:      # G5: every frame through the decoder on its own
                B, T = x.shape[:2]
                frames = denormalise(x.reshape(B * T, *x.shape[2:]), m, s)
                x = decode_latent(tokenizer, frames, snap=snap).float().clamp(-1, 1)
                x = x.reshape(B, T, *x.shape[1:])
            else:
                x = decode_latent(tokenizer, denormalise(x, m, s), snap=snap).float().clamp(-1, 1)
        out.append(from_tensor(x.cpu().numpy()))
    return np.concatenate(out)


def load_flow(path: str | Path, device: str = "cpu", root: str | Path | None = None):
    """A trained G2 checkpoint -> `(model, FlowConfig, blob)` in eval mode."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob.get("stage") != "flow":
        raise ValueError(f"{path} is not a G2 flow checkpoint")
    fc = FlowConfig(**blob["flow"])
    model = FlowModel(fc)
    model.load_state_dict(blob["model"])
    if fc.text:
        model.attach_text(TextEncoder_for(fc, device, root))
    return model.to(device).eval(), fc, blob


def TextEncoder_for(fc: FlowConfig, device: str = "cpu", root: str | Path | None = None):
    """The frozen text model a G4a config names (paths relative to `root` if given). A
    `text_device: auto` config runs it on the card whenever the drawing does."""
    from .clip import text_encoder_for
    dev = "cpu" if fc.text_device == "cpu" or device == "cpu" else None   # None: the config's
    return text_encoder_for(fc, dev, root)


def public_config(fc: FlowConfig) -> dict:
    return asdict(fc)
