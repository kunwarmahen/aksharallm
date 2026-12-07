"""Train G2, the flow-matching picture model, on pixels.

The same contract as every trainer here (`train.pid`, `STOP`, session records,
`ckpt_last.pt` / `ckpt_best.pt`, resume by default), launched by `scripts/audio.sh <run>`
for a config with a `flow:` section.

**What to watch:**

1. **val loss** is the velocity MSE on a FIXED set of val pictures, noises and times (seeded),
   so two evaluations differ only because the model did. Predicting zero velocity scores
   about 1 + E[x1^2] (the output layer starts at zero, so step 0 reads that).
2. **`seen all` / `held-out all`** at every sample: the reader on drawings of all 60
   captions, exactly as G1 is scored, so the two are compared drawing for drawing.

Read with: docs/26-pictures.md -- the chapter this implements; it ends with the order to read
these files in.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from ..config import OptimConfig, config_to_dict, load_into
from ..train import stopfile
from ..train.pretrain import claim_pid_file
from ..train.schedule import get_lr
from ..vision.image import ImageCaptions
from .codes import NULL, CodesDataset, word_ids
from .flow import FlowConfig, FlowModel, flow_loss


@dataclass
class FlowDataConfig:
    corpus: str = "data/vision/shapes64k"
    #: G3: the same corpus as normalised tokenizer latents (`pictures latents`). Used when
    #: `flow.space` is "latent"; the corpus above still supplies the captions.
    latents: str = "data/pictures/latents-imgtok-shapes-64k"
    #: The same corpus as codes (`pictures codes`): only for the copy check when scoring.
    codes: str = "data/pictures/codes-imgtok-shapes-64k"


@dataclass
class FlowTrainConfig:
    out_dir: str = "checkpoints/flow-shapes"
    batch_size: int = 64
    max_steps: int = 30000
    eval_every: int = 500
    eval_batches: int = 8
    #: Draw `sample_k` pictures for each of the 60 captions and read them back.
    sample_every: int = 2000
    sample_k: int = 2
    sample_guidance: float = 3.0
    ckpt_every: int = 1000
    log_every: int = 50
    seed: int = 1337
    resume: str | None = "auto"
    stop_after: int | None = None
    stop_at: int | None = None
    stop_after_s: float | None = None


@dataclass
class FlowRunConfig:
    name: str = "flow-shapes"
    flow: FlowConfig = field(default_factory=FlowConfig)
    data: FlowDataConfig = field(default_factory=FlowDataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: FlowTrainConfig = field(default_factory=FlowTrainConfig)


def load_flow_config(path, overrides=None) -> FlowRunConfig:
    return load_into(FlowRunConfig, path, overrides)


def phrased(captions: list[str], rng=None, offset: int = 0) -> list[str]:
    """G4a: each canonical caption said in one of the TRAINING phrasings (phrases.py), at
    random when `rng` is given, else cycling deterministically (for val)."""
    from .codes import fact_of
    from .phrases import TRAIN, phrase
    names = list(TRAIN)
    pick = ((lambda i: names[int(rng.integers(len(names)))]) if rng is not None
            else (lambda i: names[(offset + i) % len(names)]))
    return [phrase(fact_of(c), pick(i)) for i, c in enumerate(captions)]


def batch_of(ds, n: int, drop: float, rng, model=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Random training examples (pictures, or G3 latents) and their captions as the model
    reads them, `drop` of captions replaced by the empty caption. Both datasets' `batch`
    return `(float array, captions)`. A G4a model reads a random training phrasing through
    its frozen text model; G1–G3's read the three word ids."""
    imgs, caps = ds.batch(n)
    if model is not None and getattr(model, "text_proj", None) is not None:
        if getattr(ds.manifest, "kind", "shapes") == "videos":
            # G5: a clip is read in one of the video phrasings ("... that move left")
            from .video import phrased as video_phrased
            said = video_phrased([ds.manifest.facts[int(i)] for i in ds.last_picks], rng)
        elif getattr(ds.manifest, "kind", "shapes") == "coco":
            # G4c: a photo is read with one of its own five captions, at random
            from .clip import text_of
            said = [text_of(ds.manifest.facts[int(i)], i=int(rng.integers(5)))
                    for i in ds.last_picks]
        else:
            said = phrased(caps, rng)
        cond = model.condition(said)
        if drop > 0:
            cond[torch.from_numpy(rng.random(n) < drop)] = 0.0
        return torch.from_numpy(imgs), cond
    words = np.asarray([word_ids(c) for c in caps], dtype=np.int64)
    if drop > 0:
        words[rng.random(n) < drop] = NULL
    return torch.from_numpy(imgs), torch.from_numpy(words)


def rows(ds, idx: list[int]) -> tuple[np.ndarray, list[str]]:
    """Fixed examples by index, from either dataset."""
    if hasattr(ds, "rows"):
        return ds.rows(idx)
    from ..vision.image import to_tensor
    return to_tensor(np.asarray(ds.images[idx])), [ds.manifest.captions[j] for j in idx]


def state_batch(states, idx) -> tuple[torch.Tensor, torch.Tensor] | None:
    """G5c: the simulator's state of clips `idx` as `flow_loss` takes it (`state_units`, mask),
    or None when the run has no state head."""
    if states is None:
        return None
    from .flow import state_units
    idx = np.asarray(idx, dtype=np.int64)
    return (state_units(torch.from_numpy(states[0][idx])), torch.from_numpy(states[1][idx]))


@torch.no_grad()
def evaluate(model, ds, device, batch_size, batches, amp, states=None,
             out: dict | None = None) -> float:
    """Velocity MSE on the FIRST `batch_size * batches` val pictures, with noise and times
    from a fixed seed: a moving target would let "best" record the kindest noise.

    G5c: the returned number is ALWAYS the velocity loss alone, so a run with a state head
    is validated (and its "best" chosen) on exactly what its control is. With `states`, the
    head's own val loss on the same forward passes goes to `out["state"]`. A `state_cond`
    model's velocity pass is given the exact simulator state in its tokens (`val_cond`): it
    is then NOT comparable with the control's, and the run header says so."""
    was = model.training
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    gen_s = torch.Generator().manual_seed(4321)
    total, n, st_total = 0.0, 0, 0.0
    for b in range(batches):
        idx = [ds.index[i % len(ds)] for i in range(b * batch_size, (b + 1) * batch_size)]
        x, caps = rows(ds, idx)
        x1 = torch.from_numpy(x).to(device)
        if getattr(model, "text_proj", None) is not None:
            plain = getattr(ds.manifest, "kind", "shapes") in ("coco", "videos")
            words = model.condition(caps if plain else phrased(caps, offset=b), device)
        else:
            words = torch.tensor([word_ids(c) for c in caps], device=device)
        parts = {}
        with amp():
            # the velocity alone, on exactly the noise and times the control sees; the head's
            # own loss on a separate pass with its own noise (a state_t0 model moves rows to t = 0)
            if getattr(model.fc, "state_cond", False):
                flow_loss(model, x1, words, gen, state=state_batch(states, idx), parts=parts,
                          val_cond=True)
            else:
                flow_loss(model, x1, words, gen, parts=parts)
            total += parts["flow"]
            if states is not None:
                flow_loss(model, x1, words, gen_s, state=state_batch(states, idx), parts=parts)
        st_total += parts.get("state", 0.0)
        n += 1
    model.train(was)
    if out is not None and states is not None:
        out["state"] = st_total / max(n, 1)
    return total / max(n, 1)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m aksharallm.pictures.train_flow",
                                description="Train G2, flow matching in pixels (docs/26).")
    p.add_argument("config")
    p.add_argument("-o", "--override", action="append", default=[], metavar="key=value")
    args = p.parse_args(argv)

    cfg = load_flow_config(args.config, args.override)
    fc = cfg.flow
    torch.manual_seed(cfg.train.seed)
    out_dir = Path(cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = ((lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device == "cuda"
           else nullcontext)

    from .video import is_video_corpus
    if fc.space == "latent" and is_video_corpus(cfg.data.corpus):
        # G5: clips of frames, each frame the autoencoder's latent
        from .video import VideoLatentDataset
        train_ds = VideoLatentDataset(cfg.data.latents, split="train", seed=cfg.train.seed)
        val_ds = VideoLatentDataset(cfg.data.latents, split="val", seed=cfg.train.seed + 1)
        meta = train_ds.meta
        if Path(meta["tokenizer"]).resolve() != Path(fc.tokenizer).resolve():
            raise SystemExit(f"{cfg.data.latents} was encoded by {meta['tokenizer']}, but the "
                             f"config names {fc.tokenizer}: the latents and the decoder must be "
                             "the same tokenizer's")
        fc.frames, fc.channels, fc.image_size = meta["shape"][0], meta["shape"][1], meta["shape"][2]
        fc.latent_mean, fc.latent_std = meta["mean"], meta["std"]
    elif fc.space == "latent":
        # G3: the tokenizer's normalised latents. Their shape and statistics come from the
        # data, and are written into the config so every checkpoint carries them.
        from .latents import LatentDataset
        train_ds = LatentDataset(cfg.data.latents, split="train", seed=cfg.train.seed)
        val_ds = LatentDataset(cfg.data.latents, split="val", seed=cfg.train.seed + 1)
        meta = train_ds.meta
        if Path(meta["tokenizer"]).resolve() != Path(fc.tokenizer).resolve():
            raise SystemExit(f"{cfg.data.latents} was encoded by {meta['tokenizer']}, but the "
                             f"config names {fc.tokenizer}: the latents and the decoder must be "
                             "the same tokenizer's")
        fc.channels, fc.image_size = meta["shape"][0], meta["shape"][1]
        fc.latent_mean, fc.latent_std = meta["mean"], meta["std"]
    elif fc.space == "pixels":
        train_ds = ImageCaptions(cfg.data.corpus, split="train", seed=cfg.train.seed)
        val_ds = ImageCaptions(cfg.data.corpus, split="val", seed=cfg.train.seed + 1)
    else:
        raise SystemExit(f"flow.space is 'pixels' or 'latent', not {fc.space!r}")
    drop_rng = np.random.default_rng(cfg.train.seed + 2)
    encoder = None
    if fc.text:
        # G4a: the frozen text model, on the CPU (`text_device: cpu`: it reads a few hundred
        # distinct sentences once each, and its vectors are cached), or on the card for G4c's
        # 300M reading COCO (`text_device: auto`).
        from .flow import TextEncoder_for
        encoder = TextEncoder_for(fc, device)
        fc.text_dim = encoder.dim
    states = None
    if fc.state_t0 > 0 and fc.state_weight <= 0:
        raise SystemExit("flow.state_t0 moves rows to t = 0 for the state head: it needs "
                         "flow.state_weight > 0")
    if fc.state_cond and not (fc.state_weight > 0 and fc.state_t0 > 0):
        raise SystemExit("flow.state_cond draws from the head's reading at t = 0: it needs "
                         "flow.state_weight > 0 and flow.state_t0 > 0")
    if fc.state_weight > 0:
        # G5c: the state head learns from the simulator, so it needs a clip corpus whose
        # physics can be replayed (a bounce/collide world) and frames to predict
        from .video import is_video_corpus as _is_clips
        if not (fc.space == "latent" and _is_clips(cfg.data.corpus) and fc.context_frames):
            raise SystemExit("flow.state_weight needs a bounce/collide clip corpus in latent "
                             "space with context_frames > 0 (the state comes from its simulator)")
        from .bounce import corpus_states
        states = corpus_states(cfg.data.latents, cfg.data.corpus)
        if states[0].shape[2] != fc.state_slots:
            raise SystemExit(f"the simulated state has {states[0].shape[2]} slots, the head "
                             f"{fc.state_slots}")
    model = FlowModel(fc).to(device)
    if encoder is not None:
        model.attach_text(encoder)

    print(f"=== {cfg.name} ===")
    print(f"model      {model.n_params() / 1e6:.2f}M params, d {fc.d_model} x {fc.n_layers} "
          f"layers, {fc.space}: {fc.channels}x{fc.image_size}x{fc.image_size} as "
          f"{fc.grid}x{fc.grid} patches of {fc.patch}"
          + (f", {fc.frames} frames in one sequence" if fc.frames > 1 else "")
          + (f", the first {fc.context_frames} GIVEN (predicted, not drawn)" if fc.context_frames else ""))
    if fc.context_frames:
        from .bounce import TRAIN as said_in
    elif fc.frames > 1:
        from .video import TRAIN as said_in
    else:
        from .phrases import TRAIN as said_in
    reads = (f"{fc.text_len} vectors from {fc.text} (frozen, any of {len(said_in)} phrasings)"
             if fc.text else "3 words")
    print(f"sequence   time + {reads} + {fc.frames * fc.grid * fc.grid} patches, bidirectional; caption "
          f"dropped {fc.cfg_drop:.0%} of the time (for guidance)")
    src = cfg.data.latents if fc.space == "latent" else cfg.data.corpus
    what = "clips" if fc.frames > 1 else "pictures"
    print(f"corpus     {len(train_ds):,} train / {len(val_ds):,} val {what} ({src})")
    print(f"device     {device}   (step 0 predicts zero velocity: loss ~ 1 + mean(x1^2))")
    if states is not None:
        print(f"state head every frame's centre + velocity of {fc.state_slots} slots, weight "
              f"{fc.state_weight:g}"
              + (f", on the {fc.state_t0:.0%} of each batch given at t = 0 (pure-noise future)"
                 if fc.state_t0 > 0 else "") + "; val stays the velocity loss alone (comparable with the "
              "control), the head's own val is logged as val_state")
    if fc.state_cond:
        print(f"draws from the state: {model.n_cond} state tokens (one per predicted frame and "
              f"slot), fed the simulator's state + noise {fc.state_cond_noise:g} px, empty on "
              f"{fc.state_cond_drop:.0%} of rows and every head row; the sampler fills them from "
              "the head at t = 0. val gives them the exact state, so it is NOT comparable with "
              "the control's")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.optim.lr,
                            betas=(cfg.optim.beta1, cfg.optim.beta2),
                            weight_decay=cfg.optim.weight_decay)

    start_step, best = 0, float("inf")
    ckpt_last = out_dir / "ckpt_last.pt"
    resume = str(ckpt_last) if cfg.train.resume == "auto" and ckpt_last.is_file() else (
        cfg.train.resume if cfg.train.resume != "auto" else None)
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        if "optimizer" in saved:
            opt.load_state_dict(saved["optimizer"])
        if "data_rng" in saved:
            train_ds.rng.bit_generator.state = saved["data_rng"]
        if "drop_rng" in saved:
            drop_rng.bit_generator.state = saved["drop_rng"]
        start_step = int(saved.get("step", -1)) + 1
        best = float(saved.get("best_val", float("inf")))
        del saved
        print(f"resumed {resume} at step {start_step}")

    claim_pid_file(out_dir)
    stop_file = out_dir / "STOP"
    stop_now = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop_now.__setitem__("now", True))
    logf = open(out_dir / "train_log.jsonl", "a")

    def log_session(event: str, **kw):
        logf.write(json.dumps({"event": event, "time": time.time(),
                               "iso": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                               "run": cfg.name, **kw}) + "\n")
        logf.flush()

    stop_at = cfg.train.stop_at
    if cfg.train.stop_after is not None:
        stop_at = start_step + cfg.train.stop_after - 1
    run_t0 = time.time()
    stop_by = None if cfg.train.stop_after_s is None else run_t0 + cfg.train.stop_after_s
    log_session("session_start", pid=os.getpid(), start_step=start_step,
                max_steps=cfg.train.max_steps, stop_at=stop_at, stop_by=stop_by,
                params=model.n_params(), objective="flow", metric="velocity mse",
                batch_size=cfg.train.batch_size)

    if start_step >= cfg.train.max_steps:
        print(f"\nnothing to do: {cfg.name} has trained its {cfg.train.max_steps:,} steps.")
        log_session("session_end", reason="already_complete",
                    last_step=cfg.train.max_steps - 1, steps=0)
        return 0

    def save(path: Path, step: int, **extra):
        torch.save({"model": model.state_dict(), "flow": asdict(fc),
                    "config": config_to_dict(cfg), "step": step, "best_val": best,
                    "stage": "flow", "data_rng": train_ds.rng.bit_generator.state,
                    "drop_rng": drop_rng.bit_generator.state, **extra}, path)

    tokenizer = None
    scorer = [None]

    def sample(step: int) -> dict:
        nonlocal tokenizer
        from .flow import draw
        from .score import judge_drawings, tokens_of, train_code_set
        from .train import load_coder, load_tokenizer
        if tokenizer is None:
            tokenizer, _ = load_coder(fc.tokenizer, device)
            scorer[0] = (load_tokenizer(fc.score_tokenizer, device)[0] if fc.score_tokenizer
                         else tokenizer)
        # every fact the corpus can say: 60 for shapes, 270 for scenes (G4b), canonical wording
        from .phrases import all_facts, phrase
        from ..vision.image import manifest_kind
        kind = manifest_kind(cfg.data.corpus)
        if kind == "coco":       # photos: no reader; `pictures coco-report` scores them
            return None
        if kind == "videos" and fc.context_frames:   # G5b: predict a small test set
            from .bounce import report as bounce_report, world_of as bounce_world
            from .video import VideoManifest
            first = VideoManifest.load(Path(cfg.data.corpus) / "manifest.json").facts[0]
            r, _, _ = bounce_report(model, tokenizer, n_seen=180, n_each=40,
                                    guidance=cfg.train.sample_guidance, device=device,
                                    world=bounce_world(first))
            held = [v["all"] for v in r["held_out"].values() if v]
            s = {"seen_all": r["seen"]["all"], "held_out_all": float(np.mean(held)),
                 "bouncing": r["seen_bouncing"]["all"], "within": r["seen"]["where"],
                 "guidance": cfg.train.sample_guidance}
            print(f"           predicted at guidance {cfg.train.sample_guidance:g}: seen all "
                  f"{s['seen_all'] * 100:.0f}% (bouncing {s['bouncing'] * 100:.0f}%, within "
                  f"{r['tol']:g} px {s['within'] * 100:.0f}%)  |  held-out all "
                  f"{s['held_out_all'] * 100:.0f}%")
            model.train()
            return s
        if kind == "videos":     # G5: every fact once per k, each frame read, plus the motion
            from .video import all_facts as video_facts, caption_of as video_caption, judge_clips
            vfacts = video_facts()
            k = cfg.train.sample_k
            clips = draw(model, [video_caption(f) for f in vfacts for _ in range(k)],
                         guidance=cfg.train.sample_guidance, seed=0, device=device,
                         tokenizer=tokenizer, batch=32)
            r = judge_clips(vfacts, clips, k)
            held = [v["all"] for v in r["held_out"].values() if v]
            s = {"seen_all": r["seen"]["all"], "held_out_all": float(np.mean(held)),
                 "motion": r["seen"]["motion"], "steady": r["seen"]["steady"],
                 "guidance": cfg.train.sample_guidance}
            print(f"           drawn at guidance {cfg.train.sample_guidance:g}: seen all "
                  f"{s['seen_all'] * 100:.0f}% (motion {s['motion'] * 100:.0f}%, frames steady "
                  f"{s['steady'] * 100:.0f}%)  |  held-out all {s['held_out_all'] * 100:.0f}%")
            model.train()
            return s
        facts = all_facts(kind)
        caps = [phrase(f, "canonical") for f in facts]
        k = cfg.train.sample_k
        pics = draw(model, [c for c in caps for _ in range(k)],
                    guidance=cfg.train.sample_guidance, seed=0, device=device,
                    tokenizer=tokenizer)
        seen = (train_code_set(CodesDataset(cfg.data.codes, books=fc.books, split="train"))
                if Path(cfg.data.codes, "codes.npy").is_file() else set())
        r = judge_drawings(caps, k, pics, tokens_of(pics, scorer[0], fc.books, device), seen, facts)
        s = {"seen_all": r["seen"]["all"], "held_out_all": r["held_out"]["all"],
             "copies": r["seen"]["copies"], "variety": r["variety"],
             "guidance": cfg.train.sample_guidance}
        print(f"           drawn at guidance {cfg.train.sample_guidance:g}: seen all "
              f"{s['seen_all'] * 100:.0f}%  |  held-out all {s['held_out_all'] * 100:.0f}%  |  "
              f"copies {s['copies'] * 100:.0f}%  variety {s['variety'] * 100:.0f}%")
        model.train()
        return s

    model.train()
    t0 = time.time()
    ema, why, step = None, None, start_step
    for step in range(start_step, cfg.train.max_steps):
        lr = get_lr(step, base_lr=cfg.optim.lr, warmup_steps=cfg.optim.warmup_steps,
                    max_steps=cfg.train.max_steps, min_lr_ratio=cfg.optim.min_lr_ratio,
                    schedule=cfg.optim.schedule)
        for g in opt.param_groups:
            g["lr"] = lr
        x1, words = batch_of(train_ds, cfg.train.batch_size, fc.cfg_drop, drop_rng, model)
        parts = {}
        with amp():
            loss = flow_loss(model, x1.to(device), words.to(device),
                             state=state_batch(states, getattr(train_ds, "last_picks", [])
                                               if states is not None else None),
                             parts=parts)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
        opt.step()
        lv = float(loss.detach())
        ema = lv if ema is None else 0.9 * ema + 0.1 * lv

        if cfg.train.log_every and (step % cfg.train.log_every == 0
                                    or step == cfg.train.max_steps - 1):
            dt = time.time() - t0
            n_steps = max(cfg.train.log_every, 1) if step > start_step else 1
            extra = ({"flow": parts["flow"], "state": parts["state"]} if "state" in parts else {})
            logf.write(json.dumps({"step": step, "loss": lv, "ema": ema, "lr": lr,
                                   "grad_norm": float(grad_norm), "s_per_step": dt / n_steps,
                                   "time": time.time(), "elapsed": time.time() - run_t0,
                                   **extra}) + "\n")
            logf.flush()
            tag = "  <- zero velocity" if step == start_step == 0 else ""
            split = (f" = flow {parts['flow']:.4f} + {fc.state_weight:g} x state "
                     f"{parts['state']:.4f}" if extra else "")
            print(f"step {step:>6}  loss {lv:.4f}{split} (ema {ema:.4f})  lr {lr:.2e}  "
                  f"gnorm {float(grad_norm):.2f}  {dt / n_steps:.3f}s/step{tag}")
            t0 = time.time()

        if cfg.train.eval_every and step > start_step and step % cfg.train.eval_every == 0:
            vs = {}
            val = evaluate(model, val_ds, device, cfg.train.batch_size, cfg.train.eval_batches,
                           amp, states, vs)
            improved = val < best
            if improved:
                best = val
                save(out_dir / "ckpt_best.pt", step)
            logf.write(json.dumps({"step": step, "time": time.time(), "val_loss": val,
                                   **({"val_state": vs["state"]} if vs else {})}) + "\n")
            logf.flush()
            st_txt = ""
            if vs:     # in pixels: the root of the mean squared error, times the scale
                from .flow import STATE_SCALE
                st_txt = (f"  state {vs['state']:.4f} (~{(vs['state'] ** 0.5) * STATE_SCALE:.2f} px "
                          "per number)")
            print(f"           val {val:.4f}{'  *best*' if improved else ''}{st_txt}")
            t0 = time.time()

        if cfg.train.sample_every and step > start_step and step % cfg.train.sample_every == 0:
            s = sample(step)
            logf.write(json.dumps({"step": step, "time": time.time(), "score": s}) + "\n")
            logf.flush()
            t0 = time.time()

        if cfg.train.ckpt_every and step > start_step and step % cfg.train.ckpt_every == 0:
            save(ckpt_last, step, optimizer=opt.state_dict())
            t0 = time.time()

        request = None if stop_now["now"] else stopfile.read(stop_file)
        if stop_now["now"]:
            why = "SIGTERM"
        elif request is not None and (r := stopfile.reached(request, step)):
            why = r
        elif stop_at is not None and step >= stop_at:
            why = f"stop_at/stop_after reached step {stop_at}"
        elif stop_by is not None and time.time() >= stop_by:
            why = "wall-clock budget spent"
        if why:
            break

    save(ckpt_last, step, optimizer=opt.state_dict())
    val = evaluate(model, val_ds, device, cfg.train.batch_size, cfg.train.eval_batches, amp,
                   states)
    if val < best:
        best = val
        save(out_dir / "ckpt_best.pt", step)
    final = sample(step) if cfg.train.sample_k else None
    reason = why or "max_steps"
    log_session("session_end", reason=reason, last_step=step, trained_to=step,
                steps=step - start_step + 1, elapsed=time.time() - run_t0,
                final_val_loss=val, best_val=best, score=final)
    stop_file.unlink(missing_ok=True)
    print(f"\nstopped: {reason}. last step {step}, best val {best:.4f}")
    from ..vision.image import manifest_kind
    if manifest_kind(cfg.data.corpus) == "coco":
        print(f"    measure: python -m aksharallm.pictures coco-report {cfg.name} --clip clip-coco")
        return 0
    if manifest_kind(cfg.data.corpus) == "videos" and fc.context_frames:
        print(f"    measure: python -m aksharallm.pictures bounce-report {cfg.name}")
        return 0
    if manifest_kind(cfg.data.corpus) == "videos":
        print(f"    measure: python -m aksharallm.pictures video-report {cfg.name} --guidance 3")
        print(f"    draw:    python -m aksharallm.pictures video-draw {cfg.name} \"two red circles moving left\"")
        return 0
    print(f"    measure: python -m aksharallm.pictures gen-report {cfg.name} --guidance 3")
    print(f"    draw:    python -m aksharallm.pictures draw {cfg.name} \"two red circles\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
