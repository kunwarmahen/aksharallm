"""The picture line from a terminal (docs/26). Every command has a portal control on the
Pictures tab.

    python -m aksharallm.pictures read                       # the judge on the corpus: must be 100%
    python -m aksharallm.pictures report imgtok-shapes       # ladder + held-out + gallery
    python -m aksharallm.pictures compare A.json B.json      # two reports, paired per picture
    python -m aksharallm.pictures reports                    # every report so far

G1, a sentence to a picture:

    python -m aksharallm.pictures codes imgtok-shapes        # encode the corpus -> data/pictures/
    python -m aksharallm.pictures draw imggen-shapes "two red circles" --guidance 3
    python -m aksharallm.pictures gen-report imggen-shapes --guidance 3   # all 60 captions, judged
    python -m aksharallm.pictures gen-compare A.json B.json  # two G1 reports, paired

G4b, our own contrastive model as a second judge:

    python -m aksharallm.pictures scenes                     # the scenes corpus: size and place too
    python -m aksharallm.pictures clip-report clip-shapes    # beside the reader, on known pictures
    python -m aksharallm.pictures gen-report <model> --clip clip-shapes

G2, flow matching in pixels: `draw` and `gen-report` take a G2 run the same way
(`flow-shapes`), and `--steps` sets its number of Euler steps. G3 is the same in the
tokenizer's latent: `pictures latents imgtok-shapes` encodes the corpus, `flow-latent-shapes`
trains on it, and `--snap` re-quantizes a drawn latent before the decoder paints it.

G5, short videos of moving shapes:

    python -m aksharallm.pictures videos                     # the corpus: descriptions + seeds
    python -m aksharallm.pictures video-read                 # the judge on originals: must be 100%
    python -m aksharallm.pictures video-latents ae-shapes    # every frame to the latent
    python -m aksharallm.pictures video-report flow-video-shapes --guidance 1
    python -m aksharallm.pictures video-compare A.json B.json
    python -m aksharallm.pictures video-draw flow-video-shapes "two red circles moving left"

G5b, bouncing shapes, predicted from two given frames and judged against the simulator:

    python -m aksharallm.pictures bounces                    # data/vision/bounce48k
    python -m aksharallm.pictures bounce-read --through ae-shapes   # judge + baselines, ceiling
    python -m aksharallm.pictures video-latents ae-shapes --corpus data/vision/bounce48k
    python -m aksharallm.pictures bounce-report flow-bounce-shapes
    python -m aksharallm.pictures bounce-compare A.json B.json
    python -m aksharallm.pictures bounces --world collide --out data/vision/collide48k   # G5c
    python -m aksharallm.pictures bounce-read --world collide
    python -m aksharallm.pictures bounce-report flow-bounce-shapes3 --world collide  # never saw one

Training is `scripts/audio.sh imgtok-shapes` (or `python -m aksharallm.pictures.train
configs/imgtok-shapes.yaml`), `scripts/audio.sh imggen-shapes` for G1, and
`scripts/audio.sh flow-shapes` for G2.

Read with: docs/26-pictures.md -- the chapter this implements; it ends with the order to read
these files in.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

RESULTS = Path("logs/pictures")


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_checkpoint(name: str, root: Path | None = None) -> Path:
    root = root or _root()
    p = Path(name)
    for cand in (p, root / p, root / "checkpoints" / name / "ckpt_best.pt",
                 root / "checkpoints" / name / "ckpt_last.pt"):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"no checkpoint {name!r} (a .pt path, or a run in checkpoints/)")


def cmd_read(args) -> int:
    import numpy as np

    from ..vision.image import ImageCaptions
    from .reader import judge
    ds = ImageCaptions(args.corpus, split="val", val_frac=1.0)   # every picture
    n = min(args.n, len(ds)) if args.n else len(ds)
    wrong = [i for i in range(n) if not judge(np.asarray(ds.images[i]), ds.manifest.facts[i])["all"]]
    print(f"{args.corpus}: the reader is right on {n - len(wrong):,} of {n:,} pictures")
    for i in wrong[:10]:
        print(f"  #{i}: drawn {ds.manifest.facts[i]}, read "
              f"{judge(np.asarray(ds.images[i]), ds.manifest.facts[i])['read']}")
    return 0 if not wrong else 1


def cmd_scenes(args) -> int:
    from .scenes import holdout_corpus, scenes_corpus
    out = Path(args.out)
    scenes_corpus(out, n_images=args.n, seed=args.seed)
    held = Path(str(out) + "-holdout")
    holdout_corpus(held)
    print(f"held-out combinations, 64 of each -> {held}/")
    return 0


def cmd_coco(args) -> int:
    """G4c: pack COCO 2017 (train -> OUT, val -> OUT-val) as square picture corpora (64x64 by
    default; `--size 128` for the larger-photo runs)."""
    from .coco import pack
    for split in args.splits.split(","):
        out = args.out if split == "train" else f"{args.out}-{split}"
        pack(args.raw, out, split, size=args.size, limit=args.limit or None, workers=args.workers)
    return 0


def cmd_report(args) -> int:
    import torch

    from ..vision.image import ImageCaptions
    from .measure import gallery, ladder, public
    from .train import load_tokenizer
    root = _root()
    path = find_checkpoint(args.checkpoint, root)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, blob = load_tokenizer(path, device)
    pc = model.cfg
    data = (blob.get("config") or {}).get("data") or {}
    corpus = args.corpus or data.get("corpus", "data/vision/shapes")
    holdout = data.get("holdout", "data/vision/shapes-holdout")
    t = time.time()
    ds = ImageCaptions(root / corpus, split="val")
    r = ladder(model, ds, n=args.n, device=device)
    run = path.parent.name
    stem = f"report-{run}-step{blob.get('step')}"
    out_dir = root / RESULTS / stem
    pics = gallery(r, out_dir, k=args.gallery)
    print(f"{path}  ({pc.grid}x{pc.grid} grid x {pc.n_codebooks} codebooks of "
          f"{pc.codebook_size}, step {blob.get('step')})")
    print(f"{r['n']} val pictures from {corpus}; the reader on the originals: "
          f"all {r['originals']['all'] * 100:.1f}%  (must be 100: the positive control)\n")
    print("  books     bits     PSNR    count  colour   shape     all")
    for row in r["ladder"]:
        print(f"  {row['books']:>5} {row['bits']:>8.0f} {row['psnr']:>7.2f}dB "
              f"{row['count'] * 100:>6.1f}% {row['colour'] * 100:>6.1f}% "
              f"{row['shape'] * 100:>6.1f}% {row['all'] * 100:>6.1f}%")
    print("\n  codebook use (all books, val pictures):  "
          + "  ".join(f"#{u['book']} {u['used']} used / ppl {u['perplexity']:.0f}"
                      for u in r["usage"]))
    out = public(r)
    held = root / holdout
    if (held / "manifest.json").is_file():
        hd = ImageCaptions(held, split="val", val_frac=1.0)   # all of them (val_frac 0 keeps one back)
        h = ladder(model, hd, n=args.n, device=device)
        out["holdout"] = public(h) | {"corpus": holdout}
        print(f"  held-out combination ({holdout}, never drawn in training): "
              + "  ".join(f"{row['books']}b all {row['all'] * 100:.1f}%" for row in h["ladder"]))
    out |= {"checkpoint": str(path), "run": run, "step": blob.get("step"), "corpus": corpus,
            "grid": pc.grid, "n_codebooks": pc.n_codebooks, "codebook_size": pc.codebook_size,
            "gallery": [f"{stem}/{p}" for p in pics], "seconds": round(time.time() - t, 1)}
    f = root / RESULTS / f"{stem}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f}  (gallery: {out_dir}/, original then each codebook count)")
    return 0


def cmd_compare(args) -> int:
    from .measure import compare
    a, b = (json.loads(Path(f).read_text()) for f in (args.a, args.b))
    for label, key in (("val pictures", None), ("held-out combination", "holdout")):
        x, y = (a, b) if key is None else (a.get(key), b.get(key))
        if not x or not y:
            continue
        r = compare(x, y, args.books_a, args.books_b)
        p = "–" if r["p"] is None else f"{r['p']:.3g}"
        print(f"{label:<22} n {r['n']}   a {r['a'] * 100:5.1f}%   b {r['b'] * 100:5.1f}%   "
              f"b only {r['b_only']:>3}   a only {r['a_only']:>3}   p {p}")
    print(f"\na = {args.a}\nb = {args.b}")
    return 0


def cmd_reports(args) -> int:
    d = _root() / RESULTS
    files = sorted(d.glob("report-*.json")) if d.is_dir() else []
    if not files:
        print("no picture reports yet: python -m aksharallm.pictures report <run>")
        return 0
    print(f"{'report':<44} {'grid':>5} {'books':>5} {'PSNR':>7} {'all':>7} {'held out':>9}")
    for f in files:
        r = json.loads(f.read_text())
        top = r["ladder"][-1]
        h = (r.get("holdout") or {}).get("ladder", [{}])[-1].get("all")
        print(f"{f.stem:<44} {r['grid']:>3}x{r['grid']:<1} {top['books']:>5} {top['psnr']:>6.1f}dB "
              f"{top['all'] * 100:>6.1f}% " + ("–" if h is None else f"{h * 100:>8.1f}%"))
    gens = sorted(d.glob("gen-*.json"))
    if gens:
        print(f"\n{'G1 report (drawn from captions)':<44} {'k':>3} {'seen':>7} {'held out':>9} "
              f"{'copies':>7} {'variety':>8}")
        for f in gens:
            r = json.loads(f.read_text())
            print(f"{f.stem:<44} {r['k']:>3} {r['seen']['all'] * 100:>6.1f}% "
                  f"{r['held_out'].get('all', 0) * 100:>8.1f}% {r['seen']['copies'] * 100:>6.1f}% "
                  f"{r['variety'] * 100:>7.0f}%")
    return 0


def _device(name: str) -> str:
    import torch
    return ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name


def cmd_codes(args) -> int:
    from .codes import encode_corpus
    root = _root()
    path = find_checkpoint(args.tokenizer, root)
    out = args.out or f"data/pictures/codes-{path.parent.name}"
    try:
        rel = path.resolve().relative_to(root)
    except ValueError:
        rel = path
    encode_corpus(rel, args.corpus, root / out, books=args.books, device=_device(args.device))
    return 0


def _load_drawer(name: str, device: str, snap: bool = False):
    from .drawer import load_drawer
    root = _root()
    d = load_drawer(find_checkpoint(name, root), root, device)
    if snap:
        d.snap = True
    return d


def cmd_latents(args) -> int:
    from .latents import encode_latents
    root = _root()
    path = find_checkpoint(args.tokenizer, root)
    out = args.out or f"data/pictures/latents-{path.parent.name}"
    try:
        rel = path.resolve().relative_to(root)
    except ValueError:
        rel = path
    encode_latents(rel, args.corpus, root / out, books=args.books, device=_device(args.device))
    return 0


def cmd_draw(args) -> int:
    import numpy as np

    from ..vision.image import write_png
    from .codes import fact_of
    from .reader import caption, judge
    d = _load_drawer(args.checkpoint, _device(args.device), args.snap)
    pics = d.draw([args.caption] * args.n, guidance=args.guidance, temperature=args.temperature,
                  top_k=args.top_k, seed=args.seed, steps=args.steps)
    try:
        want = fact_of(args.caption)
    except ValueError:                       # a G4 sentence: judged if the words are there
        from .phrases import fact_from_text
        want = fact_from_text(args.caption)
    if want is None:
        raise SystemExit("no count, colour and shape found in the sentence; nothing to judge")
    if d.corpus_kind() == "shapes":       # a shapes model never drew size or place
        want = {k: want[k] for k in ("count", "colour", "shape")}
    verdicts = [judge(p, want) for p in pics]
    ok = sum(v["all"] for v in verdicts)
    print(f"{d.path} ({d.kind}, step {d.step}): {args.n} x {args.caption!r} at guidance "
          f"{args.guidance:g}: the reader agrees on {ok} of {args.n}")
    for i, v in enumerate(verdicts):
        r = v["read"]
        print(f"  #{i}: {'ok   ' if v['all'] else 'WRONG'} read {caption(r)}")
    gap = np.full((64, 3, 3), 255, dtype=np.uint8)
    row = np.concatenate(sum(([t, gap] for t in pics), [])[:-1], axis=1)
    out = Path(args.out or _root() / RESULTS / "draw" / (args.caption.replace(" ", "-") + ".png"))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_png(out, row.repeat(3, axis=0).repeat(3, axis=1))
    print(f"wrote {out}")
    return 0


def cmd_gen_report(args) -> int:
    from .score import gallery, public
    root = _root()
    d = _load_drawer(args.checkpoint, _device(args.device), args.snap)
    clip = None
    if args.clip:
        from .clip import load_clip
        cp = find_checkpoint(args.clip, root)
        clip = (load_clip(cp, d.device, root)[0], cp)
    r = d.report(k=args.k, guidance=args.guidance, temperature=args.temperature,
                 top_k=args.top_k, seed=args.seed, steps=args.steps, phrasing=args.phrasing,
                 clip=clip)
    run = d.path.parent.name
    stem = f"gen-{run}-step{d.step}-g{args.guidance:g}"
    if args.k != 8:                       # never overwrite the default k=8 report
        stem += f"-k{args.k}"
    if args.temperature != 1.0 or args.top_k or args.seed:
        stem += f"-t{args.temperature:g}-k{args.top_k or 0}-s{args.seed}"
    if args.steps:
        stem += f"-n{args.steps}"
    if args.snap:
        stem += "-snap"
    if args.phrasing:
        stem += f"-p{args.phrasing}"
    if args.clip:
        stem += "-clip"
    names = gallery(r, root / RESULTS / stem)
    print(f"{d.path} ({d.kind}, step {d.step}): {args.k} pictures for each of "
          f"{len(r['captions'])} captions, guidance {args.guidance:g}, {r['seconds']}s\n")
    attrs = r.get("attributes") or ["count", "colour", "shape"]
    print("                    n " + "".join(f"{a:>8}" for a in attrs) + "     all  copies")
    groups = [("seen", r["seen"]), ("held out", r["held_out"])]
    groups += [(f"  {name}", g) for name, g in (r.get("held_out_by") or {}).items()]
    for label, g in groups:
        if g.get("n"):
            print(f"  {label:<16} {g['n']:>5} " + " ".join(
                f"{g[c] * 100:>6.1f}%" for c in [*attrs, "all"]) + f" {g['copies'] * 100:>6.1f}%")
    oc = r.get("own_clip")
    if oc:
        fl = "" if oc.get("floor") is None else f" and fits above the floor {oc['floor']:.3f}"
        print(f"\n  our contrastive model ({oc['checkpoint']}): the asked caption is the closest of "
              f"{oc['candidates']}{fl}")
        for label, key in (("seen", "seen"), ("held out", "held_out")):
            g = oc[key]
            if g.get("n"):
                a = g["agreement"]
                kappa = "–" if a["kappa"] is None else f"{a['kappa']:.2f}"
                print(f"  {label:<10} top-1 {g['top1'] * 100:5.1f}%  agrees with the reader on "
                      f"{a['agree'] * 100:5.1f}% (kappa {kappa}; model only {a['model_only']}, "
                      f"reader only {a['reader_only']})")
        if oc.get("closed"):
            c = oc["closed"]
            ck = "–" if c["agreement"]["kappa"] is None else f"{c['agreement']['kappa']:.2f}"
            print(f"  without the floor (closed set): top-1 {c['top1'] * 100:.1f}%, agrees "
                  f"{c['agreement']['agree'] * 100:.1f}% (kappa {ck}); {c['none_fits']} pictures "
                  "judged 'none fits'")
    print(f"\n  variety: {r['variety'] * 100:.0f}% of the {args.k} pictures per caption are distinct")
    print("  held-out captions: " + "  ".join(
        f"{p['caption']} {p['all'] * 100:.0f}%" for p in r["per_caption"] if p["held_out"]))
    out = public(r) | {"checkpoint": str(d.path), "run": run, "step": d.step,
                       "books": d.books, "gallery": [f"{stem}/{n}" for n in names]}
    f = root / RESULTS / f"{stem}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f}  (gallery: one PNG per caption)")
    return 0


def cmd_clip_calibrate(args) -> int:
    """G4b: measure the none-fits floor on clean originals and write it beside the checkpoint."""
    import numpy as np

    from ..vision.image import ImageCaptions
    from .clip import NONE_FITS, calibrate, load_clip
    root = _root()
    path = find_checkpoint(args.checkpoint, root)
    model, blob = load_clip(path, _device(args.device), root)
    sets = []
    for corpus in ((blob.get("config") or {}).get("data") or {}).get("corpora") or []:
        ds = ImageCaptions(root / corpus, split="val")
        # the LAST val pictures: clip-report reads the first ones, so the floor is never
        # measured on the pictures it is then reported on
        idx = ds.index[-args.n:]
        sets.append((getattr(ds.manifest, "kind", "shapes"), np.asarray(ds.images[idx]),
                     [ds.manifest.facts[int(i)] for i in idx]))
    floors = calibrate(model, sets, q=args.q, device=_device(args.device))
    f = path.parent / NONE_FITS
    d = json.loads(f.read_text()) if f.is_file() else {}
    d[path.name] = {"step": blob.get("step"), "q": args.q, "n": args.n, "floors": floors,
                    "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    f.write_text(json.dumps(d, indent=1) + "\n")
    print(f"{path} (step {blob.get('step')}): a picture whose best caption fits worse than this "
          f"is judged 'none fits' ({args.q:.0%} of clean originals would be)")
    for kind, v in floors.items():
        print(f"  {kind:<8} cosine floor {v:.4f}")
    print(f"wrote {f}")
    return 0


def cmd_clip_report(args) -> int:
    """G4b: our contrastive model on pictures whose facts are known, beside the reader."""
    import numpy as np

    from ..vision.image import ImageCaptions
    from .clip import agreement, load_clip, rank
    from .phrases import all_facts
    from .reader import ATTRS, judge
    root = _root()
    device = _device(args.device)
    path = find_checkpoint(args.checkpoint, root)
    model, blob = load_clip(path, device, root)
    data = (blob.get("config") or {}).get("data") or {}
    coder = None
    if args.through:
        from .train import load_coder
        from .latents import decode_latent, picture_latent
        coder, _ = load_coder(find_checkpoint(args.through, root), device)
    sets = [(c, "val", 0.05) for c in data.get("corpora") or []]
    sets += [(h, "held out", 1.0) for h in data.get("holdouts") or []
             if (root / h / "manifest.json").is_file()]
    run = path.parent.name
    out = {"checkpoint": str(path), "run": run, "step": blob.get("step"),
           "through": args.through, "sets": []}
    print(f"{path} (step {blob.get('step')}): is each picture's own caption the closest of every "
          "caption its corpus can say?" + (f"  Pictures passed through {args.through} first."
                                           if coder else ""))
    floors = getattr(model, "none_fits", None) or {}
    print("  none-fits floor: " + (", ".join(f"{k} {v:.4f}" for k, v in floors.items()) if floors
                                   else "none calibrated (pictures clip-calibrate): closed set only"))
    print(f"\n  {'pictures':<36} {'n':>5} {'reader':>7} {'model':>7} {'closed':>7} {'show_me':>8} "
          f"{'agree':>7} {'kappa':>6}  model's misses differ in")
    for corpus, split, frac in sets:
        ds = ImageCaptions(root / corpus, split="val", val_frac=frac)
        if getattr(ds.manifest, "kind", "shapes") == "coco":
            print(f"  {corpus}: photos have no reader to agree with; see pictures coco-report")
            continue
        idx = ds.index[: args.n]
        pics = np.asarray(ds.images[idx])
        if coder is not None:
            import torch

            from ..vision.image import from_tensor, to_tensor
            x = torch.from_numpy(to_tensor(pics)).to(device)
            with torch.no_grad():
                pics = from_tensor(decode_latent(coder, picture_latent(coder, x)).cpu().numpy())
        facts = [ds.manifest.facts[int(i)] for i in idx]
        kind = getattr(ds.manifest, "kind", "shapes")
        cands = all_facts(kind)
        r = rank(model, pics, facts, cands, device=device, floor=floors.get(kind))
        # the floor is a cosine measured against CANONICAL captions; another phrasing sits on
        # its own scale, so the held-out phrasing is read closed-set
        rs = rank(model, pics, facts, cands, phrasing="show_me", device=device)
        closed = r.get("closed_top1", r["top1"])
        reader_ok = [judge(p, f)["all"] for p, f in zip(pics, facts, strict=True)]
        a = agreement(r["top1"], reader_ok)
        miss = {}
        for ok, b, f in zip(closed, r["best"], facts, strict=True):
            if not ok:
                for attr in ATTRS:
                    if attr in f and cands[b][attr] != f[attr]:
                        miss[attr] = miss.get(attr, 0) + 1
        row = {"pictures": corpus, "split": split, "kind": kind, "n": len(idx),
               "reader": float(np.mean(reader_ok)), "top1": float(np.mean(r["top1"])),
               "show_me": float(np.mean(rs["top1"])), "cos": float(np.mean(r["cos"])),
               "closed_top1": float(np.mean(closed)), "floor": floors.get(kind),
               "none_fits": int(sum(not f for f in r.get("fits", []))),
               "closed_agreement": agreement(closed, reader_ok),
               "agreement": a, "misses_by_attribute": miss,
               "correct": "".join("1" if t else "0" for t in r["top1"]),
               "reader_correct": "".join("1" if t else "0" for t in reader_ok)}
        out["sets"].append(row)
        kappa = "–" if a["kappa"] is None else f"{a['kappa']:.2f}"
        print(f"  {corpus + ' (' + split + ')':<36} {len(idx):>5} {row['reader'] * 100:>6.1f}% "
              f"{row['top1'] * 100:>6.1f}% {row['closed_top1'] * 100:>6.1f}% "
              f"{row['show_me'] * 100:>7.1f}% {a['agree'] * 100:>6.1f}% "
              f"{kappa:>6}  " + (", ".join(f"{k} {v}" for k, v in miss.items()) or "–"))
    stem = f"clip-{run}-step{blob.get('step')}" + (f"-through-{Path(args.through).stem if args.through.endswith('.pt') else args.through}"
                                                  if args.through else "")
    f = root / RESULTS / f"{stem}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f}\n  reader = the rule-based reader on the same pictures (100% on originals: "
          "the positive control);\n  model = our contrastive model's closest caption is the right "
          "one\n  (and fits above the floor: below it, 'none fits'); closed = the same without the "
          "floor; agree/kappa = the two verdicts per picture.")
    return 0


def cmd_coco_report(args) -> int:
    """G4c: draw a photo for each of the first N COCO val captions, scored by clip-coco."""
    from .clip import load_clip
    from .photos import gallery, public, report
    root = _root()
    device = _device(args.device)
    d = _load_drawer(args.checkpoint, device)
    cp = find_checkpoint(args.clip, root)
    clip, _ = load_clip(cp, device, root)
    r = report(d, clip, root / _val_corpus(args.corpus, d.blob), n=args.n, guidance=args.guidance, seed=args.seed,
               steps=args.steps, device=device, clip_path=str(cp.relative_to(root)
                                                             if cp.is_relative_to(root) else cp))
    run = d.path.parent.name
    stem = f"coco-{run}-step{d.step}-g{args.guidance:g}-n{args.n}"
    gallery(r, root / RESULTS / f"{stem}.png")
    print(f"{d.path} (step {d.step}): {args.n} COCO val captions, one drawing each, guidance "
          f"{args.guidance:g}, {r['seconds']}s; judged by {cp}")
    _photo_table(r)
    c = r["chance"]
    print(f"  {'chance':<16} {'':>7} {'':>9} {c['top1'] * 100:>6.1f}% {c['top5'] * 100:>6.1f}% "
          f"{c['top10'] * 100:>6.1f}%")
    _distance(r, "drawings")
    out = public(r) | {"checkpoint": str(d.path), "run": run, "step": d.step,
                       "gallery": [f"{stem}.png"]}
    f = root / RESULTS / f"{stem}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f}  (gallery {stem}.png: real photos above, drawings below)")
    return 0


_ROWS = {"real": "real photo", "coded": "real, coded", "drawn": "drawn"}


def _photo_table(r: dict, drawn: str = "drawn") -> None:
    small = r.get("side") and r.get("side") != r.get("judged_at")
    print(f"\n  {'':<16} {'match':>7} {'mismatch':>9} {'top-1':>7} {'top-5':>7} {'top-10':>7} "
          f"{'sharpness':>10}" + (f" {'at ' + str(r['judged_at']) + 'px':>9}" if small else ""))
    for name in ("real", "coded", "drawn"):
        if name not in r:
            continue
        x = r[name]
        label = drawn if name == "drawn" else _ROWS[name]
        print(f"  {label:<16} {x['match']:>7.3f} {x['mismatch']:>9.3f} {x['top1'] * 100:>6.1f}% "
              f"{x['top5'] * 100:>6.1f}% {x['top10'] * 100:>6.1f}% {x.get('sharpness', 1.0):>10.2f}"
              + (f" {x.get('sharpness_judged', 1.0):>9.2f}" if small else ""))


def _distance(r: dict, what: str) -> None:
    d = r["distance"]
    extra = (f"; the real photos through its autoencoder {d['coded_vs_real']:.4f}"
             if "coded_vs_real" in d else "")
    print(f"\n  distance to real photos in our features (Frechet, NOT FID): {what} "
          f"{d['drawn_vs_real']:.4f}{extra}; two halves of the real photos "
          f"{d['real_half_vs_half']:.4f}")
    print("  sharpness = fine detail (power above 1/4 cycle per pixel) against the real photos': "
          "1.00 as sharp, below blurrier")


def _val_corpus(given, blob) -> str:
    """The corpus a photo report reads: the one given, else the val half of the corpus the
    model trained on (`coco128` -> `coco128-val`), so a 128-px model is never compared with
    64-px photos by accident."""
    if given:
        return given
    corpus = ((blob.get("config") or {}).get("data") or {}).get("corpus") or "data/vision/coco64"
    corpus = str(corpus).rstrip("/")
    return corpus if corpus.endswith("-val") else f"{corpus}-val"


def cmd_ae_report(args) -> int:
    """Sharper photos: an autoencoder on the first N val photos, judged as drawings would be."""
    from .clip import load_clip
    from .photos import gallery, public, recon_compare, recon_report
    from .train import load_coder
    root = _root()
    device = _device(args.device)
    path = find_checkpoint(args.checkpoint, root)
    coder, blob = load_coder(path, device)
    cp = find_checkpoint(args.clip, root)
    clip, _ = load_clip(cp, device, root)
    r = recon_report(coder, clip, root / _val_corpus(args.corpus, blob), n=args.n, device=device,
                     clip_path=str(cp.relative_to(root) if cp.is_relative_to(root) else cp))
    run, step = path.parent.name, int(blob.get("step", -1))
    stem = f"recon-{run}-step{step}-n{args.n}"
    gallery(r, root / RESULTS / f"{stem}.png")
    print(f"{path} (step {step}): {args.n} COCO val photos through the autoencoder, "
          f"{r['seconds']}s; judged by {cp}")
    print(f"\n  PSNR {r['psnr']:.2f} dB   sharpness {r['sharpness']:.3f}")
    _photo_table(r, "reconstructed")
    _distance(r, "reconstructions")
    out = public(r) | {"checkpoint": str(path), "run": run, "step": step,
                       "gallery": [f"{stem}.png"]}
    f = root / RESULTS / f"{stem}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f}  (gallery {stem}.png: real photos above, reconstructions below)")
    if args.against:
        other = Path(args.against)
        if not other.is_file():
            hits = sorted((root / RESULTS).glob(f"recon-{args.against}-step*-n{args.n}.json"))
            if not hits:
                raise SystemExit(f"no ae-report for {args.against} at n {args.n}: run "
                                 f"pictures ae-report {args.against} first")
            other = hits[-1]
        _print_recon_compare(recon_compare(json.loads(other.read_text()), out), other, f)
    return 0


def _print_recon_compare(c: dict, a, b) -> None:
    for k, label in (("psnr", "PSNR"), ("sharpness", "closer sharpness")):
        x = c[k]
        p = "–" if x["p"] is None else f"{x['p']:.3g}"
        print(f"  {label:<17} n {c['n']}   a {x['a']:.3f}   b {x['b']:.3f}   b better "
              f"{x['b_better']}   a better {x['a_better']}   p {p}")
    print(f"\na = {a}\nb = {b}")


def cmd_ae_compare(args) -> int:
    from .photos import recon_compare
    a, b = (json.loads(Path(f).read_text()) for f in (args.a, args.b))
    _print_recon_compare(recon_compare(a, b), args.a, args.b)
    return 0


def cmd_coco_compare(args) -> int:
    from .photos import compare
    a, b = (json.loads(Path(f).read_text()) for f in (args.a, args.b))
    r = compare(a, b)
    p = "–" if r["p"] is None else f"{r['p']:.3g}"
    print(f"top-5, n {r['n']}   a {r['a'] * 100:5.1f}%   b {r['b'] * 100:5.1f}%   "
          f"b only {r['b_only']}   a only {r['a_only']}   p {p}\n\na = {args.a}\nb = {args.b}")
    return 0


def cmd_videos(args) -> int:
    from .video import videos_corpus
    videos_corpus(args.out, n_clips=args.n, seed=args.seed)
    return 0


def cmd_video_read(args) -> int:
    """The positive control: every original clip must read right. With --through, the same
    clips through an autoencoder and back: the ceiling for anything drawn in its latent."""
    import numpy as np

    from .video import VideoManifest, judge_clip, through
    man = VideoManifest.load(Path(args.corpus) / "manifest.json")
    n = min(args.n or man.n_images, man.n_images)
    idx = list(range(man.n_images - n, man.n_images))         # the val end of the corpus
    clips = np.stack([man.clip(i) for i in idx])
    label = "originals"
    if args.through:
        from .train import load_coder
        coder, _ = load_coder(find_checkpoint(args.through), _device(args.device))
        clips = np.concatenate([through(coder, clips[i:i + 64], _device(args.device))
                                for i in range(0, n, 64)])
        label = f"through {args.through}"
    rows = [judge_clip(c, man.facts[i]) for c, i in zip(clips, idx)]
    print(f"{args.corpus}: {n} clips ({label})")
    for a in ("count", "colour", "shape", "motion", "all"):
        print(f"  {a:<7} {np.mean([r[a] for r in rows]) * 100:6.2f}%")
    print(f"  frames steady {np.mean([r['steady'] for r in rows]) * 100:.2f}%")
    return 0


def cmd_video_latents(args) -> int:
    from .video import encode_video_latents
    ck = find_checkpoint(args.coder)
    name = Path(args.corpus).name
    out = args.out or f"data/pictures/latents-{ck.parent.name}-{name}"
    encode_video_latents(ck, args.corpus, out, device=_device(args.device))
    return 0


def _load_video_model(name: str, device: str, predict: bool | None = False):
    from .flow import load_flow
    from .train import load_coder
    root = _root()
    path = find_checkpoint(name, root)
    model, fc, blob = load_flow(path, device, root)
    if fc.frames < 2:
        raise SystemExit(f"{path} draws still pictures (frames {fc.frames}); use gen-report/draw")
    if predict is not None and bool(fc.context_frames) != predict:
        raise SystemExit(f"{path} " + ("predicts from given frames (G5b); use bounce-report"
                                       if fc.context_frames else
                                       "draws whole clips from a caption (G5); use video-report"))
    coder, _ = load_coder(root / fc.tokenizer if not Path(fc.tokenizer).is_absolute()
                          else fc.tokenizer, device)
    return path, model, coder, blob


def _print_video(rep: dict) -> None:
    print("                         n   count  colour   shape  motion     all  steady")
    rows = [("seen", rep["seen"])] + [(f"held out: {k}", v) for k, v in rep["held_out"].items()]
    for label, g in rows:
        if g:
            print(f"  {label:<23}{g['n']:>4} " + " ".join(
                f"{g[a] * 100:>6.1f}%" for a in ("count", "colour", "shape", "motion", "all", "steady")))


def cmd_video_report(args) -> int:
    from .video import gallery, report
    device = _device(args.device)
    path, model, coder, blob = _load_video_model(args.checkpoint, device)
    rep, clips = report(model, coder, k=args.k, guidance=args.guidance, steps=args.steps,
                        seed=args.seed, phrasing=args.phrasing, device=device)
    run = path.parent.name
    stem = f"video-{run}-step{blob.get('step')}-g{args.guidance:g}-k{args.k}"
    if args.steps:
        stem += f"-n{args.steps}"
    if args.seed:
        stem += f"-s{args.seed}"
    if args.phrasing != "canonical":
        stem += f"-p{args.phrasing}"
    root = _root()
    names = gallery(clips, rep, root / RESULTS / stem / "clips")
    print(f"{path} (G5, step {blob.get('step')}): {args.k} clips for each of "
          f"{len(rep['facts'])} captions, guidance {args.guidance:g}, {rep['seconds']}s\n")
    _print_video(rep)
    worst = sorted((p for p in rep["per_caption"] if p["held_out"]), key=lambda p: p["all"])[:5]
    print("\n  weakest held-out captions: " + "  ".join(
        f"{p['caption']} {p['all'] * 100:.0f}%" for p in worst))
    out = rep | {"checkpoint": str(path), "run": run, "step": blob.get("step"),
                 "gallery": [f"{stem}/{n}" for n in names]}
    f = root / RESULTS / f"{stem}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f}  (gallery: {stem}/clips-seen.gif, -held.gif)")
    return 0


def cmd_bounces(args) -> int:
    from .bounce import bounce_corpus
    out = args.out or {"bounce": "data/vision/bounce48k", "collide": "data/vision/collide48k",
                       "collide-angle": "data/vision/collide-angle48k"}[args.world]
    bounce_corpus(out, n_clips=args.n, seed=args.seed, world=args.world)
    return 0


def _trained_world(blob: dict) -> str:
    """The world a G5b/G5c model trained in: its corpus's first clip says (`bounce` if unknown)."""
    corpus = ((blob.get("config") or {}).get("data") or {}).get("corpus")
    m = _root() / corpus / "manifest.json" if corpus else None
    if m and m.exists():
        facts = json.loads(m.read_text()).get("facts") or [{}]
        from .bounce import world_of
        return world_of(facts[0])
    return "bounce"


def _print_bounce(rep: dict) -> None:
    if rep.get("world", "bounce") == "bounce":
        print("                         n     all   looks  within  median  | straight on  frozen")
    rows = [("seen", rep["seen"]), ("  bouncing", rep["seen_bouncing"]),
            ("  not bouncing", rep["seen_straight"])]
    walls = rep.get("world", "bounce") != "bounce"
    if walls:     # G5c: the split that matters is whether two shapes meet
        rows = [("seen", rep["seen"]), ("  colliding", rep.get("seen_colliding")),
                ("  apart", rep.get("seen_apart"))]
    rows += [(f"held out: {k}", v) for k, v in rep["held_out"].items()]
    head = any(g and "state head" in g for _, g in rows)
    if walls:
        print("                         n     all   looks  within  median  | straight on  frozen  walls only  from pixels"
              + ("  state head" if head else ""))
    for label, g in rows:
        if g:
            med = "    –" if g["median_error"] is None else f"{g['median_error']:5.2f}"
            print(f"  {label:<23}{g['n']:>4} {g['all'] * 100:6.1f}% {g['looks'] * 100:6.1f}% "
                  f"{g['where'] * 100:6.1f}%  {med}px |   {g['straight on'] * 100:6.1f}%  "
                  f"{g['frozen'] * 100:5.1f}%" + (f"   {g['walls only'] * 100:6.1f}%" if walls else "")
                  + (f"      {g['from pixels'] * 100:6.1f}%" if walls and "from pixels" in g else "")
                  + (f"     {g['state head'] * 100:6.1f}%" if "state head" in g else ""))
    for label, g in rows:
        if g and g.get("error_by_frame"):
            print(f"  median px from the physics, frame {rep.get('judged_from', 2) + 1} -> 8, {label.strip():<20}" + " ".join(
                "  –" if e is None else f"{e:4.1f}" for e in g["error_by_frame"]))
    for label, g in rows:
        if g and g.get("all_at"):
            print(f"  all, within 1/2/3/4 px, {label.strip():<30}" + " ".join(
                f"{v * 100:5.1f}%" for v in g["all_at"].values()))
    if walls:
        for label, g in rows:
            if g and g.get("follows") is not None:
                print(f"  follows the collision, {label.strip():<29}{g['follows'] * 100:5.1f}%  "
                      f"of {g['follow_frames']} frames")
        print("  (follows = after a collision, drawn shapes closer to the physics than to passing "
              f"through each other, in frames where the two differ by >= 3 px)")
    if head:
        print("  (state head = the model's own head, read halfway along its drawing path, or at its first step "
              "if trained with state_t0: every "
              f"shape's centre within {rep['tol']:g} px in every judged frame, nothing drawn)")
    print(f"  (all = right count/colour/shape in all {8 - rep.get('judged_from', 2)} judged frames AND every "
          f"shape within {rep['tol']:g} px of the physics)")



def cmd_bounce_read(args) -> int:
    """The judge on the test set's true clips (must be 100%), the two baselines, and with
    --through the same clips through an autoencoder: the ceiling for a drawing in its latent."""
    import numpy as np

    from .bounce import CLEAN, TOL, render_bounce, score, test_set
    items = test_set(world=args.world)
    true = np.stack([render_bounce(it["fact"], it["seed"]) for it in items])
    drawn = true
    label = "the true clips"
    if args.through:
        from .train import load_coder
        from .video import through
        coder, _ = load_coder(find_checkpoint(args.through, _root()), _device(args.device))
        drawn = np.concatenate([through(coder, true[i:i + 64], _device(args.device))
                                for i in range(0, len(true), 64)])
        label = f"the true clips through {args.through}"
    r = score(items, drawn, true, CLEAN[args.world])
    r["tol"] = TOL
    r["judged_from"] = CLEAN[args.world]
    print(f"{len(items)} test clips, {label}:\n")
    _print_bounce(r)
    return 0


def cmd_bounce_report(args) -> int:
    from .bounce import draws_report, gallery, report
    device = _device(args.device)
    path, model, coder, blob = _load_video_model(args.checkpoint, device, predict=True)
    jf = None if args.judge_from is None else args.judge_from - 1      # frame number -> index
    trained = _trained_world(blob)
    world = args.world or trained
    first = None
    if args.state_from != "head" and not getattr(model.fc, "state_cond", False):
        raise SystemExit(f"--state-from {args.state_from} needs a model that draws from the "
                         "state (flow.state_cond)")
    rollout = None
    if args.state_from == "rollout":
        if not args.rollout or args.draws > 1 or args.head_reads > 1:
            raise SystemExit("--state-from rollout needs --rollout RUN (rollout-collide), one draw, "
                             "and no --head-reads")
        from .rollout import load_parts
        reader, dyn, rblob = load_parts(_root() / "checkpoints" / args.rollout
                                        if not Path(args.rollout).exists() else args.rollout, device)
        rollout = (reader, dyn)
        if Path(rblob["flow"]).resolve() != Path(path).resolve():
            # The reader reads the hidden states of the model it was trained beside, so the
            # numbers are made there; any model that draws from the state can then draw from
            # them (the numbers do not depend on who draws).
            _, rmodel, rcoder, _ = _load_video_model(rblob["flow"], device, predict=True)
            if (rmodel.fc.context_frames, rmodel.fc.state_slots) != \
                    (model.fc.context_frames, model.fc.state_slots):
                raise SystemExit(f"{args.rollout}'s numbers are for {rmodel.fc.context_frames} "
                                 f"given frames and {rmodel.fc.state_slots} slots; "
                                 f"{path} draws from {model.fc.context_frames} and "
                                 f"{model.fc.state_slots}")
            print(f"numbers from {args.rollout} over {rblob['flow']}; drawn by {path}")
            rollout = (reader, dyn, rmodel, rcoder)
    if args.state_from == "truth" and args.draws > 1:
        raise SystemExit("--state-from truth is a one-draw check; drop --draws")
    if args.head_reads > 1:
        if not (getattr(model, "state_head", None) is not None
                and getattr(model.fc, "state_t0", 0.0) > 0):
            raise SystemExit("--head-reads needs a model whose head is read at t = 0 "
                             "(flow.state_t0)")
        if args.state_from == "truth" or args.draws > 1:
            raise SystemExit("--head-reads goes with one draw from the model's own head")
    if args.draws > 1:
        rep, first, true, drawn = draws_report(model, coder, draws=args.draws,
                                               guidance=args.guidance, steps=args.steps,
                                               seed=args.seed, device=device, judge_from=jf,
                                               world=world)
    else:
        rep, true, drawn = report(model, coder, guidance=args.guidance, steps=args.steps,
                                  seed=args.seed, device=device, judge_from=jf, world=world,
                                  state_from=args.state_from, head_reads=args.head_reads,
                                  rollout=rollout)
    run = path.parent.name
    stem = f"bounce-{run}-step{blob.get('step')}-g{args.guidance:g}"
    if world != trained:        # a model judged in a world it never trained in
        stem += f"-on-{world}"
    if rep["judged_from"] != rep["context"]:
        stem += f"-from{rep['judged_from'] + 1}"
    if args.steps:
        stem += f"-n{args.steps}"
    if args.seed:
        stem += f"-s{args.seed}"
    if args.state_from == "truth":
        stem += "-truthstate"
    if args.head_reads > 1:
        stem += f"-reads{args.head_reads}"
    if args.state_from == "rollout":
        stem += f"-rollout-{Path(args.rollout).name}"
    root = _root()
    names = gallery(true, drawn, rep, root / RESULTS / stem / "clips")
    print(f"{path} (G5b, step {blob.get('step')}): {len(rep['items'])} test clips, the first "
          f"{rep['context']} frames given, judged from frame {rep['judged_from'] + 1}, "
          f"guidance {args.guidance:g}, {rep['seconds']}s\n")
    info = {"checkpoint": str(path), "run": run, "step": blob.get("step"),
            "gallery": [f"{stem}/{n}" for n in names]}
    if first is not None:       # draw 0 alone: the one-draw report this consensus pairs with
        print("draw 0 alone (the ordinary one-draw report):")
        _print_bounce(first)
        f0 = root / RESULTS / f"{stem}-draws{args.draws}-first.json"
        f0.write_text(json.dumps(first | info, indent=1))
        print(f"\nwrote {f0}\n\nthe consensus of {args.draws} draws (each shape's centre "
              f"averaged over the draws that look right):")
        stem += f"-draws{args.draws}"
    _print_bounce(rep)
    if first is not None:
        _print_noise(rep)
    out = rep | info
    f = root / RESULTS / f"{stem}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f}  (gallery: {info['gallery'][0]}: true above drawn)")
    if first is not None:
        print(f"pair them: python -m aksharallm.pictures bounce-compare {f0} {f}")
    return 0


def _print_noise(rep: dict) -> None:
    """The sampler's noise against the model's belief, from a several-draws report."""
    print(f"\n  of {rep['draws']} draws per clip: how far one draw is from the physics, split into "
          "how far the draws' average is (bias) and how far the draws are from each other (spread)")
    print("                          frames  one draw    bias  spread  spread share  best of "
          f"{rep['draws']}")
    for g, n in rep["noise"].items():
        if n:
            b = rep["best_of"].get(g)
            print(f"  {g.replace('_', ' '):<24}{n['frames']:>6}  {n['single']:6.2f}px "
                  f"{n['bias']:6.2f}px {n['spread']:6.2f}px     {n['spread_share'] * 100:5.1f}%   "
                  + ("    –" if b is None else f"{b * 100:5.1f}%"))
    c = rep["noise"].get("seen_colliding")
    if c:
        print("  colliding, by frame (one draw / bias / spread, px): " + "  ".join(
            "–" if x is None else f"{x['single']:.1f}/{x['bias']:.1f}/{x['spread']:.1f}"
            for x in c["by_frame"]))
    print("  (one draw^2 = bias^2 + spread^2 exactly. Spread is what averaging draws removes; bias "
          "is the model's belief, which no sampler setting can. best of = any one draw right, an "
          "oracle that needs the truth to pick)")


def cmd_rollout_check(args) -> int:
    """G5c, find then carry forward: every combination of {the simulator's own given state, the
    shape reader's} x {the exact simulator, the learned dynamics}, judged on the collide test
    set as numbers (no drawing), beside the state head. Puts a miss on the half that made it."""
    import numpy as np
    import torch
    from .bounce import (FRAMES, collides_from, head_verdict, position_error, render_bounce,
                         clip_state, test_set)
    from .flow import load_flow, read_head, state_pixels
    from .rollout import carry_forward, load_parts
    from .train import load_coder
    device = _device(args.device)
    root = _root()
    rp = root / "checkpoints" / args.run if not Path(args.run).exists() else Path(args.run)
    reader, dyn, rblob = load_parts(rp, device)
    model, fc, _ = load_flow(Path(rblob["flow"]), device, root)
    model.eval()
    coder, _ = load_coder(Path(fc.tokenizer), device)
    c, S = fc.context_frames, fc.state_slots
    items = test_set(args.n_seen, args.n_each, world="collide")
    true = np.stack([render_bounce(it["fact"], it["seed"]) for it in items])
    t0 = time.time()
    res = carry_forward(model, coder, reader, dyn, items, true, device)
    head = None
    if getattr(model, "state_head", None) is not None:      # the state head, read once at t = 0
        from .bounce import context_latents, phrase
        hs, g = [], torch.Generator().manual_seed(0)
        with torch.no_grad():
            for i in range(0, len(items), 64):
                part = items[i:i + 64]
                x = torch.randn((len(part), fc.frames, fc.channels, fc.image_size, fc.image_size),
                                generator=g).to(device)
                x[:, :c] = context_latents(coder, true[i:i + 64], fc, device)
                hs.append(state_pixels(read_head(model, x, model.condition(
                    [phrase(it["fact"]) for it in part], device))).cpu().numpy())
        head = np.concatenate(hs)
    cols = ["truth+exact", "reader+exact", "truth+learned", "reader+learned"] + (["state head"] if head is not None else [])
    verdicts = {k: [] for k in cols}
    given_err = []
    for j, (it, r) in enumerate(zip(items, res)):
        n = it["fact"]["count"]
        ts, _ = clip_state(it["fact"], it["seed"], S)
        given_err.append(max(position_error(r["given"][t], ts[t, :n, :2]) for t in range(c)))
        for k in cols:
            st = (ts if k == "truth+exact" else head[j] if k == "state head" else r[k])
            verdicts[k].append(bool(head_verdict(st, true[j], it, c)[0]))
    groups = {"seen": [i for i, it in enumerate(items) if it["group"] == "seen"]}
    groups["colliding"] = [i for i in groups["seen"] if collides_from(items[i], c)]
    groups["apart"] = [i for i in groups["seen"] if i not in set(groups["colliding"])]
    for g in sorted({it["group"] for it in items} - {"seen"}):
        groups[g] = [i for i, it in enumerate(items) if it["group"] == g]
    kind = getattr(reader, "kind", "hidden")
    out = {"run": rp.name, "flow": rblob["flow"], "reader": kind,
           "contact_weight": rblob.get("contact_weight", 0.0), "n": len(items), "seconds": round(time.time() - t0, 1),
           "rows": {g: {"n": len(ix), "given_px_median": float(np.median([given_err[i] for i in ix])),
                        **{k: float(np.mean([verdicts[k][i] for i in ix])) for k in cols}}
                    for g, ix in groups.items() if ix},
           "verdicts": {k: "".join("1" if v else "0" for v in vs) for k, vs in verdicts.items()}}
    seen_by = "the given frames' pixels" if kind == "pixels" else "the flow model's patch states"
    print(f"{rp.name}: reader ({seen_by}) "
          f"+ dynamics over {rblob['flow']}, {len(items)} collide test clips, "
          f"within {2:g} px in every predicted frame (numbers, nothing drawn), {out['seconds']}s\n")
    print(f"  {'':<22}{'n':>5}  {'given px':>8}  " + "  ".join(f"{k:>14}" for k in cols))
    for g, row in out["rows"].items():
        print(f"  {g:<22}{row['n']:>5}  {row['given_px_median']:>8.2f}  "
              + "  ".join(f"{row[k] * 100:>13.1f}%" for k in cols))
    print("\n  (given px = median over clips of the reader's worst centre error on the given frames;"
          "\n   truth = the simulator's own state at the last given frame; exact = the simulator;"
          "\n   learned = the dynamics this run trained. truth+exact is the judge's own check: 100%.)")
    f = root / RESULTS / f"rollout-{rp.name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f}")
    return 0


def cmd_dynamics_check(args) -> int:
    """G5c: where the learned dynamics loses. Started from the simulator's own state (no reader),
    each clip's first event splits the rollout: learned all the way, learned up to the frame
    before the event then exact, exact up to it then learned. Numbers only; CPU in seconds."""
    import numpy as np
    from .bounce import MAX_COUNT, test_set
    from .rollout import ARMS, NUDGES, dynamics_breakdown, load_parts, nudged
    root = _root()
    rp = root / "checkpoints" / args.run if not Path(args.run).exists() else Path(args.run)
    _, dyn, blob = load_parts(rp, _device(args.device))
    items = [it for it in test_set(args.n_seen, args.n_each, world="collide") if it["group"] == "seen"]
    t0 = time.time()
    out = dynamics_breakdown(dyn, items, args.given, MAX_COUNT, tol=args.tol)
    out |= {"run": rp.name, "substeps": blob.get("dynamics_substeps", 1),
            "kind": blob.get("dynamics_kind", "pairs"),
            "contact_weight": blob.get("contact_weight", 0.0),
            "seconds": round(time.time() - t0, 1)}
    print(f"{rp.name}: the learned dynamics ({out['kind']}, {out['substeps']} sub-steps a frame) from the TRUE state "
          f"at frame {args.given}, {len(items)} seen collide test clips, every shape within "
          f"{args.tol:g} px of the simulator in every predicted frame (nominal centres, shapes "
          f"matched by identity), {out['seconds']}s\n")
    print(f"  {'':<12}{'n':>5}  " + "  ".join(f"{a:>20}" for a in ARMS))
    for kind, row in out["rows"].items():
        print(f"  {kind:<12}{row['n']:>5}  " + "  ".join(
            f"{row[a] * 100:>19.1f}%" if a in row else f"{'–':>20}" for a in ARMS))
    for kind, row in out["rows"].items():
        e = row.get("event")
        if not e:
            continue
        what = "collision" if kind == "colliding" else "wall bounce"
        print(f"\n  the first {what}, as the dynamics met it from the exact state one frame before "
              f"({e['shapes']} shapes; the true change of velocity, median {e['true_change_px']:.2f} px/frame):")
        print(f"    velocity error after the event's frame, median |px/frame|: along the normal "
              f"{e['along_px']:.2f}, across it {e['across_px']:.2f}; speed {e['speed_px']:.2f} "
              f"(signed {e['speed_signed_px']:+.2f}), direction {e['angle_deg']:.1f} deg")
        print(f"    share of the true turn made in the event's frame, median {e['turned_median']:.2f}; "
              + ", ".join(f"turns {k} {v * 100:.0f}%" for k, v in e["turns"].items()))
        print("    median px from the simulator, frames from the event on: "
              + "  ".join(f"{x:.2f}" for x in row["after_px"]))
        if "approach_px" in row:
            print(f"    the learned approach, px off at the frame before the event: median "
                  f"{row['approach_px']['median']:.2f}, 90th percentile {row['approach_px']['p90']:.2f}")
        print("    the exact simulator from the true state nudged at that frame, within "
              f"{args.tol:g} px: " + ", ".join(f"{sg:g} px {row[nudged(sg)] * 100:.1f}%"
                                               for sg in NUDGES if nudged(sg) in row))
    print("\n  (normal = the line between the two centres for a collision, the wall's axis for a wall;"
          "\n   learned = rollout-check's truth+learned, judged here on nominal centres, so it differs a"
          "\n   little from that table, which reads blob centres from the rendered clip)")
    f = root / RESULTS / f"dynamics-{rp.name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f}")
    return 0


def cmd_bounce_compare(args) -> int:
    from .bounce import compare
    a, b = (json.loads(Path(f).read_text()) for f in (args.a, args.b))
    try:
        res = compare(a, b, a_head=args.a_head, b_head=args.b_head)
    except ValueError as e:
        raise SystemExit(str(e))
    for part, r in res.items():
        p = "–" if r["p"] is None else f"{r['p']:.3g}"
        print(f"{part:<20} n {r['n']:>4}   a {r['a'] * 100:5.1f}%   b {r['b'] * 100:5.1f}%   "
              f"b only {r['b_only']:>3}   a only {r['a_only']:>3}   p {p}")
    print(f"\na = {args.a}{'  (its state head)' if args.a_head else ''}\n"
          f"b = {args.b}{'  (its state head)' if args.b_head else ''}")
    return 0


def cmd_video_compare(args) -> int:
    from .video import compare
    a, b = (json.loads(Path(f).read_text()) for f in (args.a, args.b))
    for part, r in compare(a, b, by_fact=args.by_fact).items():
        p = "–" if r["p"] is None else f"{r['p']:.3g}"
        print(f"{part:<20} n {r['n']:>4}   a {r['a'] * 100:5.1f}%   b {r['b'] * 100:5.1f}%   "
              f"b only {r['b_only']:>3}   a only {r['a_only']:>3}   p {p}")
    print(f"\na = {args.a}\nb = {args.b}")
    return 0


def cmd_video_draw(args) -> int:
    from .flow import draw
    from .video import judge_clip, strip, write_gif
    device = _device(args.device)
    path, model, coder, blob = _load_video_model(args.checkpoint, device)
    clips = draw(model, [args.caption] * args.n, guidance=args.guidance, steps=args.steps,
                 seed=args.seed, device=device, tokenizer=coder)
    want = _video_fact(args.caption)
    print(f"{path} (G5, step {blob.get('step')}): {args.n} x {args.caption!r} at guidance "
          f"{args.guidance:g}")
    for i, c in enumerate(clips):
        if want:
            v = judge_clip(c, want)
            print(f"  #{i}: {'ok   ' if v['all'] else 'WRONG'} moved {v['read_motion']}, "
                  f"frames steady {v['steady'] * 100:.0f}%")
    if not want:
        print("  (no count, colour, shape and motion found in the sentence: not judged)")
    out = Path(args.out or _root() / RESULTS / "draw" / (args.caption.replace(" ", "-") + ".gif"))
    write_gif(out, clips, cols=min(args.n, 8), scale=3)
    from ..vision.image import write_png
    write_png(out.with_suffix(".png"), strip(clips, scale=2))
    print(f"wrote {out} (and the frames as {out.with_suffix('.png').name})")
    return 0


def _video_fact(text: str) -> dict | None:
    """One count, colour, shape and motion word in a sentence -> a fact, else None."""
    import re

    from .phrases import fact_from_text
    from .video import MOTIONS
    f = fact_from_text(text)
    moves = {w for w in re.findall(r"[a-z]+", text.lower()) if w in MOTIONS}
    if f is None or len(moves) != 1:
        return None
    return {"count": f["count"], "colour": f["colour"], "shape": f["shape"], "motion": moves.pop()}


def cmd_gen_compare(args) -> int:
    from .score import compare
    a, b = (json.loads(Path(f).read_text()) for f in (args.a, args.b))
    for part, r in compare(a, b, by_fact=args.by_fact).items():
        p = "–" if r["p"] is None else f"{r['p']:.3g}"
        print(f"{part:<10} n {r['n']:>4}   a {r['a'] * 100:5.1f}%   b {r['b'] * 100:5.1f}%   "
              f"b only {r['b_only']:>3}   a only {r['a_only']:>3}   p {p}")
    print(f"\na = {args.a}\nb = {args.b}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m aksharallm.pictures",
                                 description="The picture line: tokenizer reports (docs/26).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("read", help="the rule-based reader on a corpus (the positive control)")
    s.add_argument("--corpus", default="data/vision/shapes")
    s.add_argument("--n", type=int, default=0, help="first N pictures (0 = all)")
    s.set_defaults(fn=cmd_read)
    s = sub.add_parser("scenes", help="G4b: render the scenes corpus (size and place as well)")
    s.add_argument("--out", default="data/vision/scenes64k")
    s.add_argument("--n", type=int, default=64000)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_scenes)
    s = sub.add_parser("coco", help="G4c: pack COCO 2017 photos + captions (64x64, or --size 128)")
    s.add_argument("--raw", default="data/coco/raw", help="folder with the three downloaded zips")
    s.add_argument("--out", default="data/vision/coco64")
    s.add_argument("--size", type=int, default=64, help="side in pixels (64, or 128 for the "
                                                       "larger-photo runs)")
    s.add_argument("--splits", default="val,train")
    s.add_argument("--limit", type=int, default=0, help="first N photos per split (0 = all)")
    s.add_argument("--workers", type=int, default=12)
    s.set_defaults(fn=cmd_coco)
    s = sub.add_parser("report", help="reconstruct val pictures at each codebook count and judge them")
    s.add_argument("checkpoint", help="a .pt, or a run name (checkpoints/<run>/ckpt_best.pt)")
    s.add_argument("--n", type=int, default=256, help="pictures to judge")
    s.add_argument("--gallery", type=int, default=8, help="pictures to save as PNG rows")
    s.add_argument("--corpus", default=None, help="default: the corpus the run trained on")
    s.add_argument("--device", default="cpu", help="cpu (default), cuda or auto")
    s.set_defaults(fn=cmd_report)
    s = sub.add_parser("compare", help="two reports, paired picture by picture")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--books-a", type=int, default=None, help="codebook count of a (default: all)")
    s.add_argument("--books-b", type=int, default=None, help="codebook count of b (default: all)")
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("reports", help="every picture report, one line each")
    s.set_defaults(fn=cmd_reports)
    s = sub.add_parser("codes", help="G1: encode a picture corpus with a trained tokenizer")
    s.add_argument("tokenizer", help="a .pt, or a tokenizer run name")
    s.add_argument("--corpus", default="data/vision/shapes")
    s.add_argument("--books", type=int, default=None, help="codebooks to keep (default: all)")
    s.add_argument("--out", default=None, help="default: data/pictures/codes-<run>")
    s.add_argument("--device", default="cpu")
    s.set_defaults(fn=cmd_codes)
    for name, fn, hlp in (("draw", cmd_draw, "G1: draw pictures for one caption"),
                          ("gen-report", cmd_gen_report, "G1: draw every caption and judge it")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("checkpoint", help="a .pt, or a G1 / G2 run name")
        if name == "draw":
            s.add_argument("caption", help="three words: count colour shape, e.g. 'two red circles'")
            s.add_argument("--n", type=int, default=8)
            s.add_argument("--out", default=None, help="PNG path (default logs/pictures/draw/)")
        else:
            s.add_argument("--k", type=int, default=8, help="pictures per caption")
            s.add_argument("--phrasing", default=None,
                           help="G4a: say the 60 captions in this phrasing (pictures/phrases.py: "
                                "a training one such as picture_of, or held-out show_me / "
                                "in_colour); default: the three-word captions")
        s.add_argument("--guidance", type=float, default=3.0, help="1 = no guidance")
        s.add_argument("--temperature", type=float, default=1.0)
        s.add_argument("--top-k", type=int, default=None)
        s.add_argument("--steps", type=int, default=None, help="G2/G3: Euler steps (default: the config's)")
        s.add_argument("--snap", action="store_true",
                       help="G3: re-quantize each drawn latent onto the codebooks before decoding")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--device", default="cpu", help="cpu (default), cuda or auto")
        if name == "gen-report":
            s.add_argument("--clip", default=None,
                           help="G4b: also score every picture with our contrastive model "
                                "(a .pt or run name, e.g. clip-shapes), beside the reader")
        s.set_defaults(fn=fn)
    s = sub.add_parser("coco-report", help="G4c: draw from COCO val captions, judged by clip-coco")
    s.add_argument("checkpoint", help="a G4c flow model (.pt or run name, e.g. flow-coco)")
    s.add_argument("--clip", default="clip-coco", help="the contrastive model that judges")
    s.add_argument("--corpus", default=None,
                   help="val photos (default: the val half of the corpus the model trained on)")
    s.add_argument("--n", type=int, default=1000, help="captions (one drawing each)")
    s.add_argument("--guidance", type=float, default=3.0)
    s.add_argument("--steps", type=int, default=None)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device", default="cpu")
    s.set_defaults(fn=cmd_coco_report)
    s = sub.add_parser("ae-report", help="sharper photos: an autoencoder on COCO val photos "
                                         "(PSNR, sharpness, judged by clip-coco)")
    s.add_argument("checkpoint", help="a photo autoencoder (.pt or run name, e.g. ae-coco-gan)")
    s.add_argument("--clip", default="clip-coco", help="the contrastive model that judges")
    s.add_argument("--corpus", default=None,
                   help="val photos (default: the val half of the corpus the model trained on)")
    s.add_argument("--n", type=int, default=1000, help="photos")
    s.add_argument("--against", default=None,
                   help="pair with another autoencoder's report (a .json, or a run name whose "
                        "ae-report at the same --n exists)")
    s.add_argument("--device", default="cpu")
    s.set_defaults(fn=cmd_ae_report)
    s = sub.add_parser("ae-compare", help="two ae-reports on the same photos, paired per photo")
    s.add_argument("a")
    s.add_argument("b")
    s.set_defaults(fn=cmd_ae_compare)
    s = sub.add_parser("coco-compare", help="G4c: two coco-reports on the same captions, paired")
    s.add_argument("a")
    s.add_argument("b")
    s.set_defaults(fn=cmd_coco_compare)
    s = sub.add_parser("clip-calibrate", help="G4b: measure the none-fits floor on clean originals")
    s.add_argument("checkpoint", help="a .pt, or a run name (clip-shapes)")
    s.add_argument("--q", type=float, default=0.01,
                   help="share of clean originals the floor refuses (default 0.01)")
    s.add_argument("--n", type=int, default=2048, help="val originals per corpus (the last ones)")
    s.add_argument("--device", default="cpu")
    s.set_defaults(fn=cmd_clip_calibrate)
    s = sub.add_parser("clip-report", help="G4b: our contrastive model on known pictures, beside the reader")
    s.add_argument("checkpoint", help="a .pt, or a run name (clip-shapes)")
    s.add_argument("--n", type=int, default=512, help="pictures per set")
    s.add_argument("--through", default=None,
                   help="pass every picture through this coder first (e.g. ae-shapes): damaged "
                        "pictures, where the reader is not 100%%")
    s.add_argument("--device", default="cpu")
    s.set_defaults(fn=cmd_clip_report)
    s = sub.add_parser("latents", help="G3: encode a picture corpus to normalised tokenizer latents")
    s.add_argument("tokenizer", help="a .pt, or a tokenizer run name")
    s.add_argument("--corpus", default="data/vision/shapes64k")
    s.add_argument("--books", type=int, default=None, help="codebooks summed into the latent (default: all)")
    s.add_argument("--out", default=None, help="default: data/pictures/latents-<run>")
    s.add_argument("--device", default="cpu")
    s.set_defaults(fn=cmd_latents)
    s = sub.add_parser("gen-compare", help="two gen-reports, paired per (caption, sample)")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--by-fact", action="store_true",
                   help="G4a: pair two phrasings of the same facts (the captions differ)")
    s.set_defaults(fn=cmd_gen_compare)
    s = sub.add_parser("videos", help="G5: the moving-shapes corpus (descriptions + seeds)")
    s.add_argument("--out", default="data/vision/videos48k")
    s.add_argument("--n", type=int, default=48000)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_videos)
    s = sub.add_parser("video-read", help="G5: the judge on original clips (must be 100%%), or "
                                          "on them through an autoencoder (--through)")
    s.add_argument("--corpus", default="data/vision/videos48k")
    s.add_argument("--n", type=int, default=500, help="last N clips (0 = all)")
    s.add_argument("--through", default=None, help="an autoencoder: the ceiling for drawings")
    s.add_argument("--device", default="cpu")
    s.set_defaults(fn=cmd_video_read)
    s = sub.add_parser("video-latents", help="G5: every clip's frames to the autoencoder's latent")
    s.add_argument("coder", help="the autoencoder (a .pt or a run name)")
    s.add_argument("--corpus", default="data/vision/videos48k")
    s.add_argument("--out", default=None)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_video_latents)
    s = sub.add_parser("video-report", help="G5: draw all 180 captions k times and judge every frame")
    s.add_argument("checkpoint")
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--guidance", type=float, default=1.0)
    s.add_argument("--steps", type=int, default=None)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--phrasing", default="canonical",
                   help="canonical, video_of, that_move, watch, or going (never trained on)")
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_video_report)
    s = sub.add_parser("video-compare", help="G5: two video reports, paired clip by clip")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--by-fact", action="store_true", help="two phrasings of the same facts")
    s.set_defaults(fn=cmd_video_compare)
    s = sub.add_parser("video-draw", help="G5: draw one sentence as clips (GIF + frame strip)")
    s.add_argument("checkpoint")
    s.add_argument("caption")
    s.add_argument("--n", type=int, default=4)
    s.add_argument("--guidance", type=float, default=1.0)
    s.add_argument("--steps", type=int, default=None)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=None)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_video_draw)
    s = sub.add_parser("bounces", help="G5b: the bouncing-shapes corpus (descriptions + seeds)")
    s.add_argument("--out", default=None, help="default data/vision/bounce48k (collide48k)")
    s.add_argument("--n", type=int, default=48000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--world", choices=("bounce", "collide", "collide-angle"), default="bounce",
                   help="collide (G5c): the shapes also bounce off each other")
    s.set_defaults(fn=cmd_bounces)
    s = sub.add_parser("bounce-read", help="G5b: the judge and the baselines on the test set's "
                       "true clips (must be 100%%), or through an autoencoder")
    s.add_argument("--through", default=None, help="an autoencoder: the ceiling for drawings")
    s.add_argument("--device", default="cpu")
    s.add_argument("--world", choices=("bounce", "collide", "collide-angle"), default="bounce")
    s.set_defaults(fn=cmd_bounce_read)
    s = sub.add_parser("bounce-report", help="G5b: predict every test clip from its first given "
                       "frames and judge it against the physics")
    s.add_argument("checkpoint")
    s.add_argument("--guidance", type=float, default=1.0)
    s.add_argument("--steps", type=int, default=None)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device", default="auto")
    s.add_argument("--judge-from", type=int, default=None, metavar="FRAME",
                   help="judge from this frame number (1-8) on; default: the first one the model "
                        "draws. Pair a 2-frame model with a 3-frame one with --judge-from 4")
    s.add_argument("--draws", type=int, default=1, metavar="K",
                   help="draw every clip K times (seeds seed + k*1000003, so draw 0 is the "
                        "ordinary report): writes draw 0's report and the consensus of K, and "
                        "splits the miss into the model's belief (bias) and the sampler's noise")
    s.add_argument("--world", choices=("bounce", "collide", "collide-angle"), default=None,
                   help="the test clips' world; default the one the model trained in. "
                        "--world collide on a bounce model: what never seeing a collision costs")
    s.add_argument("--rollout", default=None, metavar="RUN",
                   help="with --state-from rollout: the reader + dynamics to draw from "
                        "(checkpoints/RUN/rollout.pt, trained by pictures.train_rollout)")
    s.add_argument("--state-from", choices=("head", "truth", "rollout"), default="head",
                   help="G5c, a model that draws from the state (flow.state_cond): fill its state "
                        "tokens from its own head (the result) or from the simulator (how closely "
                        "the drawing follows the numbers it is given; never a result)")
    s.add_argument("--head-reads", type=int, default=1, metavar="K",
                   help="G5c, a state_t0 model: read its head K times at t = 0, each with fresh "
                        "noise in the predicted frames, and average the readings slot by slot; "
                        "a model that draws from the state draws from the average")
    s.set_defaults(fn=cmd_bounce_report)
    s = sub.add_parser("rollout-check", help="G5c: the shape reader and the learned dynamics, "
                       "each half scored apart (numbers, nothing drawn)")
    s.add_argument("run", help="rollout run (checkpoints/RUN/rollout.pt)")
    s.add_argument("--device", default="auto")
    s.add_argument("--n-seen", type=int, default=900)
    s.add_argument("--n-each", type=int, default=120)
    s.set_defaults(fn=cmd_rollout_check)
    s = sub.add_parser("dynamics-check", help="G5c: where the learned dynamics loses -- before an "
                       "event, at it, or after (from the true state; numbers only, CPU)")
    s.add_argument("run", help="rollout run (checkpoints/RUN/rollout.pt)")
    s.add_argument("--device", default="cpu")
    s.add_argument("--given", type=int, default=3, help="frames given (the drawing model's context_frames)")
    s.add_argument("--tol", type=float, default=2.0)
    s.add_argument("--n-seen", type=int, default=900)
    s.add_argument("--n-each", type=int, default=120)
    s.set_defaults(fn=cmd_dynamics_check)
    s = sub.add_parser("bounce-compare", help="G5b: two bounce reports, paired clip by clip")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--a-head", action="store_true",
                   help="G5c: pair a's state head verdicts instead of its drawings")
    s.add_argument("--b-head", action="store_true",
                   help="G5c: pair b's state head verdicts instead of its drawings")
    s.set_defaults(fn=cmd_bounce_compare)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
