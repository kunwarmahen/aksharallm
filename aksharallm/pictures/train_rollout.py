"""Train G5c's find-then-carry-forward parts (`rollout.py`): the shape reader over a frozen
flow model's given frames, then the learned dynamics over the simulator's states.

    python -m aksharallm.pictures.train_rollout configs/rollout-collide.yaml

Both parts are small and the flow model is frozen (read under no_grad), so this is minutes on
the card, not hours. Writes `<out_dir>/rollout.pt` and `<out_dir>/train_log.jsonl`.

Read with: docs/26-pictures.md -- the chapter this implements; it ends with the order to read these files in.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ..config import load_into
from .rollout import (BestWeights, PixelReader, RolloutConfig, RolloutRunConfig, ShapeReader,
                      dynamics_loss, frame_input, guarded_step, make_dynamics, save_parts)


def load_rollout_config(path, overrides=None) -> RolloutConfig:
    """`configs/rollout-*.yaml` (a top-level `rollout:` section); overrides as `rollout.key=v`
    or plain `key=v`."""
    ovs = [o if o.startswith("rollout.") else f"rollout.{o}" for o in (overrides or [])]
    return load_into(RolloutRunConfig, path, ovs).rollout


def _flow(cfg: RolloutConfig, device):
    from .flow import load_flow
    from .train import load_coder
    root = Path.cwd()
    model, fc, _ = load_flow(Path(cfg.flow), device, root)
    if not fc.context_frames:
        raise SystemExit(f"{cfg.flow} draws whole clips; the reader needs given frames (G5b/G5c)")
    coder, _ = load_coder(Path(fc.tokenizer), device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval(), coder


def reader_val(model, reader, ds, states, masks, device, n: int = 512) -> float:
    """Median over val clips of the worst given-frame centre error (px, best pairing)."""
    from .bounce import position_error
    c = model.fc.context_frames
    idx = ds.index[:n]
    errs = []
    with torch.no_grad():
        for i in range(0, len(idx), 64):
            part = idx[i:i + 64]
            hid = _hidden(model, ds, part, device, seed=i)
            for j, k in enumerate(part):
                cnt = int(masks[k].sum())
                errs.append(max(position_error(reader.read(hid[j, t][None], [cnt])[0],
                                               states[k, t, :cnt, :2]) for t in range(c)))
    return float(np.median(errs))


def _render_one(args):
    from .bounce import render_bounce
    from .reader import foreground
    fact, seed = args
    return np.stack([foreground(f) for f in render_bounce(fact, seed)])


def render_masks(latents: str, idx, progress=print) -> np.ndarray:
    """`(len(idx), FRAMES, 64, 64)` uint8: every frame of those corpus clips as the foreground
    mask the pixel reader reads (rendered from the manifest's facts and seeds, the same clips
    the latents were encoded from), in a fork pool: ~3 ms a clip."""
    import multiprocessing as mp
    from .video import VideoManifest
    d = Path(latents)
    man = VideoManifest.load(Path(json.loads((d / "meta.json").read_text())["corpus"]) / "manifest.json")
    jobs = [(man.facts[k], man.seeds[k]) for k in idx]
    t0 = time.time()
    with mp.get_context("fork").Pool(max(1, min(16, (os.cpu_count() or 2) - 1))) as pool:
        out = np.stack(pool.map(_render_one, jobs, chunksize=256)).astype(np.uint8)
    if progress:
        progress(f"rendered {len(out):,} clips x {out.shape[1]} frames in {time.time() - t0:.0f}s")
    return out


def pixel_reader_val(reader, masks_px, states, masks, idx, c: int, device) -> float:
    """`reader_val` for the pixel reader: median over val clips of the worst given-frame centre
    error (px, best pairing), frames 0..c-1, against the nominal centres."""
    from .bounce import position_error
    errs = []
    for j, k in enumerate(idx):
        cnt = int(masks[k].sum())
        x = torch.from_numpy(masks_px[j, :c].astype(np.float32))[:, None].to(device)
        reads = reader.read(x, [cnt] * c)
        errs.append(max(position_error(reads[t], states[k, t, :cnt, :2]) for t in range(c)))
    return float(np.median(errs))


def blob_val(masks_px, states, masks, idx, shapes, c: int) -> float:
    """The same number for plain blob centres minus each shape's mean centroid offset: the
    bar a learned pixel reader must clear."""
    from .bounce import centroid_offset, position_error
    from .reader import blobs
    errs = []
    for j, k in enumerate(idx):
        cnt = int(masks[k].sum())
        off = centroid_offset(shapes[k])
        e = 0.0
        for t in range(c):
            big = [b for b in blobs(masks_px[j, t].astype(bool)) if len(b) >= 4]
            got = np.stack([b.mean(0) for b in big]) - off if big else np.zeros((0, 2))
            e = max(e, position_error(got, states[k, t, :cnt, :2]))
        errs.append(e)
    return float(np.median(errs))


def dynamics_val(dyn, states, masks, idx, start: int, device) -> tuple[float, float]:
    """Median and 90th percentile, over val clips, of the worst centre error (px) of a roll
    from the simulator's own state at frame `start` to the end."""
    from .flow import state_pixels, state_units
    st = state_units(torch.from_numpy(states[idx])).to(device)
    pr = torch.from_numpy(masks[idx]).to(device)
    with torch.no_grad():
        pred = state_pixels(dyn.roll(st[:, start], pr, st.shape[1] - 1 - start).cpu())
    true = torch.from_numpy(states[idx][:, start + 1:])
    err = ((pred[..., :2] - true[..., :2]).norm(dim=-1) * torch.from_numpy(masks[idx])[:, None].float())
    worst = err.amax(dim=(1, 2)).numpy()
    return float(np.median(worst)), float(np.percentile(worst, 90))


def _hidden(model, ds, idx, device, seed: int):
    x, caps = ds.rows(list(idx))
    fc = model.fc
    c = fc.context_frames
    x1 = torch.from_numpy(x).to(device)
    g = torch.Generator().manual_seed(seed)
    xt = torch.randn(x1.shape, generator=g).to(device)
    xt[:, :c] = x1[:, :c]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(str(device) == "cuda")):
        _, hid = model(xt, torch.zeros(len(xt), device=device), model.condition(caps, device),
                       want_hidden=True)
    return hid[:, :c].float()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m aksharallm.pictures.train_rollout",
                                description="Train G5c's shape reader and learned dynamics (docs/26).")
    p.add_argument("config")
    p.add_argument("-o", "--override", action="append", default=[], metavar="key=value")
    args = p.parse_args(argv)
    cfg = load_rollout_config(args.config, args.override)
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from .bounce import corpus_states
    from .flow import STATE_SCALE, state_units
    from .video import VideoLatentDataset
    model, coder = _flow(cfg, device)
    fc = model.fc
    c = fc.context_frames
    train_ds = VideoLatentDataset(cfg.latents, split="train", seed=cfg.seed)
    val_ds = VideoLatentDataset(cfg.latents, split="val", seed=cfg.seed + 1)
    states, masks = corpus_states(cfg.latents)
    cell_px = 64 / fc.grid
    pixels = cfg.reader_kind == "pixels"
    if cfg.reader_kind not in ("hidden", "pixels"):
        raise SystemExit(f"reader_kind must be 'hidden' or 'pixels', not {cfg.reader_kind!r}")
    reader = (PixelReader(cfg.reader_width, cfg.reader_blocks) if pixels else
              ShapeReader(fc.d_model, fc.grid, cell_px, cfg.reader_hidden)).to(device)
    if cfg.reader_from:
        reader = borrow_reader(cfg, device)
    dyn = make_dynamics(cfg.dynamics_kind, cfg.dynamics_hidden, cfg.dynamics_substeps).to(device)
    dyn_steps = cfg.dynamics_steps
    if cfg.dynamics_from:
        from .rollout import load_parts
        _, dyn, db = load_parts(cfg.dynamics_from, device)
        dyn_steps = 0
    logf = open(out_dir / "train_log.jsonl", "a")
    # The run contract every trainer here keeps, so the portal sees a live run (not "idle")
    # and has a step budget for progress and ETA: our pid in the run directory, and a
    # session_start/session_end bracket. Steps restart at 0 for the dynamics part, so
    # max_steps counts both parts and progress is exact when the reader is borrowed
    # (reader_from), which is how these runs are made.
    from ..train.pretrain import claim_pid_file
    claim_pid_file(out_dir)
    run_t0 = time.time()
    total = (0 if cfg.reader_from else cfg.reader_steps) + dyn_steps

    def log_session(event: str, **kw):
        logf.write(json.dumps({"event": event, "time": time.time(), "run": cfg.name, **kw}) + "\n")
        logf.flush()

    log_session("session_start", pid=os.getpid(), start_step=0, max_steps=total,
                objective="rollout",
                batch_size=cfg.dynamics_batch if dyn_steps else cfg.reader_clips)
    print(f"=== {cfg.name} ===")
    if pixels:
        print(f"reads      the {c} given frames' pixels (foreground mask, 64x64); "
              f"{cfg.flow} draws from the result")
    else:
        print(f"reads      {cfg.flow} (frozen): the final patch states of its {c} given frames, "
              f"{fc.grid}x{fc.grid} patches of {cell_px:g} px")
    print(f"reader     {sum(q.numel() for q in reader.parameters()) / 1e3:.0f}K params, "
          + (f"from {cfg.reader_from} (not trained here)" if cfg.reader_from else
             f"pixels, {cfg.reader_blocks} dilated blocks x {cfg.reader_width}, {cfg.reader_steps} "
             f"steps x {cfg.reader_clips} clips (every frame)" if pixels else
             f"{cfg.reader_steps} steps x {cfg.reader_batch}"))
    if cfg.dynamics_from:
        print(f"dynamics   from {cfg.dynamics_from} ({dyn.substeps} network step(s) a frame; "
              f"not trained here)")
    else:
        print(f"dynamics   {sum(q.numel() for q in dyn.parameters()) / 1e3:.0f}K params, "
              f"{cfg.dynamics_kind}, {cfg.dynamics_substeps} network step(s) a frame, "
              f"{cfg.dynamics_steps} steps x {cfg.dynamics_batch}, rolled from frame {c} to the end "
              f"(noise {cfg.input_noise_px} px on the start)")
    print(f"corpus     {len(train_ds):,} train / {len(val_ds):,} val clips ({cfg.latents})")

    # 1. the reader
    rng = np.random.default_rng(cfg.seed)
    if pixels and cfg.reader_from:
        va = np.asarray(val_ds.index[:512])
        rv = pixel_reader_val(reader, render_masks(cfg.latents, va), states, masks, va, c, device)
    elif pixels:
        rv = train_pixel_reader(cfg, reader, train_ds, val_ds, states, masks, c, device, rng, logf)
    else:
        rv = train_hidden_reader(cfg, model, reader, train_ds, val_ds, states, masks, device, rng, logf)
    reader.eval()
    rest(cfg, model, reader, dyn, dyn_steps, train_ds, val_ds, states, masks, c, device, rng,
         logf, rv, out_dir, log_session, run_t0)
    return 0


def train_hidden_reader(cfg, model, reader, train_ds, val_ds, states, masks, device, rng, logf) -> float:
    c = model.fc.context_frames
    opt = torch.optim.AdamW(reader.parameters(), lr=cfg.reader_lr, weight_decay=0.0)
    t0 = time.time()
    for step in range(0 if cfg.reader_from else cfg.reader_steps):
        lr = cfg.reader_lr * min(1.0, (step + 1) / 200) * 0.5 * (1 + np.cos(np.pi * step / cfg.reader_steps))
        for gp in opt.param_groups:
            gp["lr"] = lr
        idx = rng.choice(train_ds.index, size=cfg.reader_batch)
        hid = _hidden(model, train_ds, idx, device, seed=int(rng.integers(1 << 30)))
        cen = torch.from_numpy(states[idx][:, :c, :, :2]).to(device)
        pres = torch.from_numpy(masks[idx]).to(device)
        loss, bce, pos = reader.loss(hid, cen, pres)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == cfg.reader_steps - 1:
            line = {"part": "reader", "step": step, "loss": float(loss.detach()), "bce": bce,
                    "pos_px2": pos, "lr": lr, "time": time.time()}
            msg = f"reader   step {step:>5}  loss {float(loss.detach()):.4f}  bce {bce:.4f}  pos {pos ** 0.5:.2f} px"
            if cfg.eval_every and (step % cfg.eval_every == 0 or step == cfg.reader_steps - 1) and step:
                v = reader_val(model, reader.eval(), val_ds, states, masks, device)
                reader.train()
                line["val_px"] = v
                msg += f"   val: worst given-frame error, median {v:.2f} px"
            logf.write(json.dumps(line) + "\n"); logf.flush()
            print(msg + f"  ({time.time() - t0:.0f}s)")
    reader.eval()
    return reader_val(model, reader, val_ds, states, masks, device)


def train_pixel_reader(cfg, reader, train_ds, val_ds, states, masks, c, device, rng, logf) -> float:
    """The pixel reader on every frame of the training clips (rendered once), judged on the
    given frames of the first 512 val clips, beside plain blob centres on the same frames."""
    from .video import VideoManifest
    tr = np.asarray(train_ds.index)
    va = np.asarray(val_ds.index[:512])
    px_tr = render_masks(cfg.latents, tr)
    px_va = render_masks(cfg.latents, va)
    man = VideoManifest.load(Path(json.loads((Path(cfg.latents) / "meta.json").read_text())["corpus"])
                             / "manifest.json")
    shapes = [f["shape"] for f in man.facts]
    bv = blob_val(px_va, states, masks, va, shapes, c)
    print(f"blob centres (minus each shape's mean offset) on the same val frames: worst given-frame "
          f"error, median {bv:.2f} px")
    logf.write(json.dumps({"part": "reader", "blob_val_px": bv, "time": time.time()}) + "\n")
    opt = torch.optim.AdamW(reader.parameters(), lr=cfg.reader_lr, weight_decay=0.0)
    F_ = px_tr.shape[1]
    best = BestWeights()
    t0 = time.time()
    for step in range(cfg.reader_steps):
        lr = cfg.reader_lr * min(1.0, (step + 1) / 200) * 0.5 * (1 + np.cos(np.pi * step / cfg.reader_steps))
        for gp in opt.param_groups:
            gp["lr"] = lr
        j = rng.integers(0, len(tr), size=cfg.reader_clips)
        x = torch.from_numpy(px_tr[j].reshape(-1, 64, 64).astype(np.float32))[:, None].to(device)
        k = tr[j]
        cen = torch.from_numpy(states[k][:, :, :, :2].reshape(-1, states.shape[2], 2)).to(device)
        pres = torch.from_numpy(np.repeat(masks[k], F_, axis=0)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(str(device) == "cuda")):
            loss, bce, pos = reader.loss(x, cen, pres)
        guarded_step(reader.parameters(), opt, loss, 1.0)
        last = step == cfg.reader_steps - 1
        if step % 100 == 0 or last:
            line = {"part": "reader", "step": step, "loss": float(loss.detach()), "bce": bce,
                    "pos_px2": pos, "lr": lr, "time": time.time()}
            msg = f"reader   step {step:>5}  loss {float(loss.detach()):.4f}  bce {bce:.4f}  pos {pos ** 0.5:.3f} px"
            if cfg.eval_every and step and (step % cfg.eval_every == 0 or last):
                v = pixel_reader_val(reader.eval(), px_va, states, masks, va, c, device)
                reader.train()
                line["val_px"] = v
                msg += f"   val: worst given-frame error, median {v:.3f} px (blob centres {bv:.2f})"
                if best.offer(reader, v, step):
                    msg += "  (best)"
            logf.write(json.dumps(line) + "\n"); logf.flush()
            print(msg + f"  ({time.time() - t0:.0f}s)")
    reader.eval()
    if best.step is not None and best.step != cfg.reader_steps - 1:
        best.restore(reader)
        print(f"keeping the reader of step {best.step} (val {best.val:.3f} px)")
    return pixel_reader_val(reader, px_va, states, masks, va, c, device)


def borrow_reader(cfg, device):
    """`reader_from`'s trained reader, refused if it is another kind or read another model."""
    from .rollout import load_parts
    reader, _, blob = load_parts(cfg.reader_from, device)
    got = getattr(reader, "kind", "hidden")
    if got != cfg.reader_kind:
        raise SystemExit(f"{cfg.reader_from} holds a {got!r} reader; this config says "
                         f"reader_kind {cfg.reader_kind!r}")
    if Path(blob["flow"]).resolve() != Path(cfg.flow).resolve():
        raise SystemExit(f"{cfg.reader_from}'s reader read {blob['flow']}, not {cfg.flow}")
    return reader


def rest(cfg, model, reader, dyn, dyn_steps, train_ds, val_ds, states, masks, c, device, rng,
         logf, rv, out_dir, log_session, run_t0):
    from .flow import STATE_SCALE, state_units

    # 2. the dynamics
    su = state_units(torch.from_numpy(states)).to(device)
    mk = torch.from_numpy(masks).to(device)
    tr = np.asarray(train_ds.index)
    opt = torch.optim.AdamW(dyn.parameters(), lr=cfg.dynamics_lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(cfg.seed + 5)
    noise = cfg.input_noise_px / STATE_SCALE
    noise_vel = None if cfg.input_noise_vel_px is None else cfg.input_noise_vel_px / STATE_SCALE
    t0 = time.time()
    val_idx = np.asarray(val_ds.index)
    best = BestWeights()
    skipped = 0
    contact = None
    if cfg.contact_weight and dyn_steps:
        from .bounce import corpus_contacts
        contact = torch.from_numpy(corpus_contacts(cfg.latents)).to(device)
        ti = torch.from_numpy(tr).to(device)
        share = float(contact[ti, c:].sum() / (mk[ti].sum() * (su.shape[1] - c)))
        print(f"contact    frames around a collision weigh {1 + cfg.contact_weight:g}x in the "
              f"loss ({share:.0%} of the predicted (frame, shape) entries)")
    for step in range(dyn_steps):
        lr = cfg.dynamics_lr * min(1.0, (step + 1) / 500) * 0.5 * (1 + np.cos(np.pi * step / cfg.dynamics_steps))
        for gp in opt.param_groups:
            gp["lr"] = lr
        idx = torch.from_numpy(rng.choice(tr, size=cfg.dynamics_batch)).to(device)
        # mostly from the last given frame, as it is used; sometimes earlier, for more examples
        start = c - 1 if rng.random() < 0.7 else int(rng.integers(0, su.shape[1] - 2))
        w = None if contact is None else 1 + cfg.contact_weight * contact[idx, start + 1:].float()
        loss = dynamics_loss(dyn, su[idx], mk[idx], start, noise, gen, noise_vel, weight=w)
        if not guarded_step(dyn.parameters(), opt, loss, 1.0):
            skipped += 1
        if step % 500 == 0 or step == cfg.dynamics_steps - 1:
            sps = (time.time() - t0) / step if step else None
            line = {"part": "dynamics", "step": step, "loss": float(loss.detach()), "lr": lr,
                    "time": time.time(), "elapsed": time.time() - t0, "s_per_step": sps,
                    "eta_s": None if sps is None else (cfg.dynamics_steps - 1 - step) * sps,
                    "skipped": skipped}
            msg = f"dynamics step {step:>5}  loss {float(loss.detach()):.6f}"
            if skipped:
                msg += f"  ({skipped} non-finite steps skipped)"
            if cfg.eval_every and step and (step % (cfg.eval_every * 4) == 0 or step == cfg.dynamics_steps - 1):
                med, p90 = dynamics_val(dyn.eval(), states, masks, val_idx, c - 1, device)
                dyn.train()
                line.update(val_px=med, val_p90_px=p90)
                msg += f"   val: worst centre error over 5 frames, median {med:.2f} px, p90 {p90:.2f}"
                if best.offer(dyn, med, step):
                    msg += "  (best)"
            logf.write(json.dumps(line) + "\n"); logf.flush()
            print(msg + f"  ({time.time() - t0:.0f}s)")
    dyn.eval()
    dm, dp = dynamics_val(dyn, states, masks, val_idx, c - 1, device)
    if dyn_steps:
        best.offer(dyn, dm, cfg.dynamics_steps - 1)
    if dyn_steps and best.step != cfg.dynamics_steps - 1:
        if not best.restore(dyn):
            raise SystemExit("the dynamics never reached a finite validation error; nothing saved")
        print(f"keeping the weights of step {best.step} (val {best.val:.2f} px; the last were "
              f"{dm:.2f})")
        dm, dp = dynamics_val(dyn, states, masks, val_idx, c - 1, device)
    save_parts(out_dir, cfg, reader, dyn, {"flow": cfg.flow, "reader_val_px": rv,
                                           "dynamics_val_px": dm, "dynamics_val_p90_px": dp,
                                           "dynamics_step": best.step, "skipped_steps": skipped,
                                           "reader_kind": cfg.reader_kind,
                                           "dynamics_from": cfg.dynamics_from,
                                           "contact_weight": cfg.contact_weight})
    last = (0 if cfg.reader_from else cfg.reader_steps) + dyn_steps - 1
    log_session("session_end", reason="max_steps", last_step=last, trained_to=last,
                elapsed=time.time() - run_t0)
    print(f"\nreader: worst given-frame error on val, median {rv:.3f} px "
          f"(the hidden-state reader: 0.31; the state head: ~1.5)")
    print(f"dynamics: rolled from the simulator's state at frame {c}, worst centre error over the "
          f"5 frames on val, median {dm:.2f} px, p90 {dp:.2f}")
    print(f"wrote {out_dir / 'rollout.pt'}\n    measure: python -m aksharallm.pictures rollout-check "
          f"{out_dir.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
