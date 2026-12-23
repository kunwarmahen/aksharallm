"""The Pictures tab's back end: the picture tokenizer's reports, its gallery, and two jobs.

* **reports** — every `pictures report` on disk (`logs/pictures/report-*.json`): the ladder
  (PSNR and what the reader sees, at each count of codebooks), the held-out combination,
  codebook use. Read beside the originals' row, the reader's positive control.
* **gallery** — the PNG rows the report wrote (original, then each codebook count), sent as
  data URIs with the report so the page needs no file route and can never be pointed at a
  file outside `logs/pictures/`.
* **compare** — two reports, paired picture by picture (`measure.compare`).
* **jobs** — `pictures report` (on the CPU) and `pictures read`, detached through `CliJobs`,
  the command printed. Training is the dashboard's Start (`imgtok-shapes` is in `LAUNCHERS`).
* **G1, a sentence to a picture** — `draw` runs inline on the CPU (128 sampling steps of a
  ~5M transformer, a second or two) and returns each picture with what the reader saw in it;
  `gen-*.json` reports (all 60 captions, seen and held-out) list, open and pair like the
  tokenizer's; `pictures codes` and `pictures gen-report` are jobs.
* **G4c, from a sentence to a photo** — `coco-*.json` reports (`pictures coco-report`): every
  number for the drawings beside the same number for the real photos of those captions, and
  chance; the gallery (real above, drawn below); the report as a job.
* **G4b, a judge that learned** — our own contrastive model (`stage: clip`): its
  `clip-*.json` reports (the model beside the reader on known pictures, and on pictures damaged
  by a coder), `pictures clip-report` and `pictures scenes` as jobs, and `--clip` on a
  gen-report, whose `own_clip` block the G1 report view shows.

Read with: docs/26-pictures.md -- the chapter this implements; it ends with the order to read
these files in.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import torch

from ..audio.ttsreports import finite
from .jobs import CliJobs, JobError

RESULTS = Path("logs/pictures")
_NAME = re.compile(r"^(report|gen|clip|coco|recon|video|bounce)-[A-Za-z0-9_.-]+\.json$")


class PicturesError(RuntimeError):
    pass


def _corpus_kind(corpus: Path) -> str:
    from ..vision.image import manifest_kind
    return manifest_kind(corpus)


class Pictures:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.jobs = CliJobs(self.root, "logs/pictures/jobs", "aksharallm.pictures")

    def checkpoints(self) -> list[dict]:
        """Picture tokenizers, recognised by the `stage` their trainer writes."""
        out = []
        for path in sorted(self.root.glob("checkpoints/*/ckpt_*.pt")):
            try:
                blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            except Exception:
                continue
            if blob.get("stage") != "picture":
                continue
            pc = blob.get("picture") or {}
            grid = pc.get("image_size", 64) // (2 ** len(pc.get("channels") or [0, 0, 0]))
            out.append({"rel": str(path.relative_to(self.root)), "step": blob.get("step"),
                        "grid": grid, "n_codebooks": pc.get("n_codebooks"),
                        "codebook_size": pc.get("codebook_size"),
                        "mtime": path.stat().st_mtime})
        return sorted(out, key=lambda r: r["mtime"], reverse=True)

    def generators(self) -> list[dict]:
        """Drawing models: G1 (`stage == "picgen"`, codes) and G2 (`stage == "flow"`, pixels)."""
        out = []
        for path in sorted(self.root.glob("checkpoints/*/ckpt_*.pt")):
            try:
                blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            except Exception:
                continue
            stage = blob.get("stage")
            if stage not in ("picgen", "flow"):
                continue
            pg = blob.get(stage) or {}
            corpus = ((blob.get("config") or {}).get("data") or {}).get("corpus")
            kind = _corpus_kind(self.root / corpus) if corpus else "shapes"
            out.append({"rel": str(path.relative_to(self.root)), "step": blob.get("step"),
                        "corpus_kind": kind,
                        "kind": ("G1" if stage == "picgen" else
                                 "G5b" if int(pg.get("context_frames") or 0) > 0 else
                                 "G5" if int(pg.get("frames") or 1) > 1 else "G4" if pg.get("text")
                                 else "G3" if pg.get("space") == "latent" else "G2"),
                        "books": pg.get("books"), "tokenizer": pg.get("tokenizer"),
                        "best_val": blob.get("best_val"), "mtime": path.stat().st_mtime})
        return sorted(out, key=lambda r: r["mtime"], reverse=True)

    def clips(self) -> list[dict]:
        """G4b contrastive models, recognised by `stage == "clip"`."""
        out = []
        for path in sorted(self.root.glob("checkpoints/*/ckpt_*.pt")):
            try:
                blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            except Exception:
                continue
            if blob.get("stage") != "clip":
                continue
            from ..pictures.clip import read_floor
            out.append({"rel": str(path.relative_to(self.root)), "step": blob.get("step"),
                        "best_val": blob.get("best_val"), "mtime": path.stat().st_mtime,
                        "floors": read_floor(path, blob.get("step"))})
        # newest run first, and within a run its best checkpoint before its last
        return sorted(out, key=lambda r: (-r["mtime"] // 3600, "ckpt_best" not in r["rel"]))

    def coders(self) -> list[dict]:
        """Tokenizers and autoencoders a clip-report can pass pictures through (damage)."""
        out = list(self.checkpoints())
        for path in sorted(self.root.glob("checkpoints/*/ckpt_best.pt")):
            try:
                blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            except Exception:
                continue
            if blob.get("stage") == "autoencoder":
                out.append({"rel": str(path.relative_to(self.root)), "step": blob.get("step")})
        return out

    def clip_reports(self) -> list[dict]:
        out = []
        for p in sorted((self.root / RESULTS).glob("clip-*.json"),
                        key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text())
                out.append({"name": p.name, "run": d.get("run"), "step": d.get("step"),
                            "through": d.get("through"),
                            "sets": [{k: x.get(k) for k in ("pictures", "split", "kind", "n",
                                                            "reader", "top1", "show_me",
                                                            "agreement", "misses_by_attribute",
                                                            "closed_top1", "floor", "none_fits")}
                                     for x in d.get("sets") or []]})
            except (OSError, ValueError, KeyError):
                continue
        return out

    def photo_coders(self) -> list[dict]:
        """Autoencoders trained on photos (an `ae-report` measures how sharp they are)."""
        from ..vision.image import manifest_kind
        out = []
        for c in self.coders():
            try:
                blob = torch.load(self.root / c["rel"], map_location="cpu", weights_only=False,
                                  mmap=True)
                corpus = ((blob.get("config") or {}).get("data") or {}).get("corpus")
                if blob.get("stage") == "autoencoder" and corpus and \
                        manifest_kind(self.root / corpus) == "coco":
                    adv = (blob.get("config") or {}).get("adversarial") or {}
                    out.append(c | {"adversarial": float(adv.get("weight") or 0) > 0})
            except Exception:
                continue
        return out

    def coco_reports(self) -> list[dict]:
        """Photo reports (`coco-*`, drawings) and autoencoder reports (`recon-*`, the real photos
        through an autoencoder): the same table, so a drawing is read against its ceiling."""
        out = []
        files = [*(self.root / RESULTS).glob("coco-*.json"), *(self.root / RESULTS).glob("recon-*.json")]
        for p in sorted(files, key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text())
                out.append({"name": p.name, "run": d.get("run"), "step": d.get("step"),
                            "n": d.get("n"), "guidance": d.get("guidance"),
                            "kind": "recon" if p.name.startswith("recon-") else "draw",
                            "top5": d["drawn"]["top5"], "real_top5": d["real"]["top5"],
                            "sharpness": d["drawn"].get("sharpness")})
            except (OSError, ValueError, KeyError):
                continue
        return out

    def gen_reports(self) -> list[dict]:
        out = []
        for p in sorted((self.root / RESULTS).glob("gen-*.json"),
                        key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text())
                out.append({"name": p.name, "run": d.get("run"), "step": d.get("step"),
                            "k": d.get("k"), "guidance": d.get("guidance"),
                            "seen_all": d["seen"]["all"],
                            "held_out_all": (d.get("held_out") or {}).get("all"),
                            "copies": d["seen"].get("copies"), "variety": d.get("variety"),
                            "corpus_kind": d.get("corpus_kind", "shapes"),
                            "own_clip": ((d.get("own_clip") or {}).get("seen") or {}).get("top1")})
            except (OSError, ValueError, KeyError):
                continue
        return out

    def video_reports(self) -> list[dict]:
        """G5 reports (`video-*`): every caption drawn k times, every frame read back."""
        out = []
        for p in sorted((self.root / RESULTS).glob("video-*.json"),
                        key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text())
                held = {k: (v or {}).get("all") for k, v in (d.get("held_out") or {}).items()}
                out.append({"name": p.name, "run": d.get("run"), "step": d.get("step"),
                            "k": d.get("k"), "guidance": d.get("guidance"),
                            "phrasing": d.get("phrasing"), "seen_all": d["seen"]["all"],
                            "motion": d["seen"]["motion"], "steady": d["seen"]["steady"],
                            "held_out": held})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return out

    def bounce_reports(self) -> list[dict]:
        """G5b reports (`bounce-*`): every test clip predicted from its first two frames."""
        out = []
        for p in sorted((self.root / RESULTS).glob("bounce-*.json"),
                        key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text())
                held = {k: (v or {}).get("all") for k, v in (d.get("held_out") or {}).items()}
                out.append({"name": p.name, "run": d.get("run"), "step": d.get("step"),
                            "guidance": d.get("guidance"), "seen_all": d["seen"]["all"],
                            "bouncing": (d.get("seen_bouncing") or {}).get("all"),
                            "straight_on": (d.get("seen_bouncing") or {}).get("straight on"),
                            "world": d.get("world") or "bounce",
                            "colliding": (d.get("seen_colliding") or {}).get("all"),
                            "draws": d.get("draws"),
                            "held_out": held})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return out

    def rollouts(self) -> list[dict]:
        """G5c find-then-carry-forward runs (`checkpoints/<run>/rollout.pt`): a shape reader over
        a frozen flow model plus learned dynamics, made by `pictures.train_rollout`."""
        out = []
        for p in sorted((self.root / "checkpoints").glob("*/rollout.pt"),
                        key=lambda p: p.stat().st_mtime, reverse=True):
            out.append({"run": p.parent.name, "rel": str(p.relative_to(self.root))})
        return out

    def rollout_checks(self) -> list[dict]:
        """`rollout-check` results (`logs/pictures/rollout-<run>.json`): each half scored apart."""
        out = []
        for p in sorted((self.root / RESULTS).glob("rollout-*.json"),
                        key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text())
                out.append({"name": p.name, "run": d.get("run"), "flow": d.get("flow"),
                            "reader": d.get("reader", "hidden"),
                            "contact_weight": d.get("contact_weight", 0.0), "rows": d["rows"]})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return out

    def dynamics_checks(self) -> list[dict]:
        """`dynamics-check` results (`logs/pictures/dynamics-<run>.json`): where the learned
        dynamics loses, from the true state, split at each clip's first event."""
        out = []
        for p in sorted((self.root / RESULTS).glob("dynamics-*.json"),
                        key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text())
                out.append({"name": p.name, "run": d.get("run"), "substeps": d.get("substeps"),
                            "kind": d.get("kind", "pairs"),
                            "contact_weight": d.get("contact_weight", 0.0),
                            "tol": d.get("tol"), "rows": d["rows"]})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return out

    def bounce_corpus(self) -> dict:
        m = self.root / "data/vision/bounce48k/manifest.json"
        lat = self.root / "data/pictures/latents-ae-shapes-bounce48k/latents.npy"
        cm = self.root / "data/vision/collide48k/manifest.json"           # G5c
        clat = self.root / "data/pictures/latents-ae-shapes-collide48k/latents.npy"
        am = self.root / "data/vision/collide-angle48k/manifest.json"
        alat = self.root / "data/pictures/latents-ae-shapes-collide-angle48k/latents.npy"
        return {"ready": m.is_file(), "latents": lat.is_file(),
                "collide": {"ready": cm.is_file(), "latents": clat.is_file()},
                "angle": {"ready": am.is_file(), "latents": alat.is_file()}}

    def video_corpus(self) -> dict:
        m = self.root / "data/vision/videos48k/manifest.json"
        lat = self.root / "data/pictures/latents-ae-shapes-videos48k/latents.npy"
        return {"ready": m.is_file(), "latents": lat.is_file()}

    def reports(self) -> list[dict]:
        folder = self.root / RESULTS
        out = []
        for p in sorted(folder.glob("report-*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text())
                top = d["ladder"][-1]
                held = ((d.get("holdout") or {}).get("ladder") or [{}])[-1].get("all")
                out.append({"name": p.name, "run": d.get("run"), "step": d.get("step"),
                            "grid": d.get("grid"), "n_codebooks": d.get("n_codebooks"),
                            "n": d.get("n"), "psnr": top["psnr"], "all": top["all"],
                            "holdout_all": held})
            except (OSError, ValueError, KeyError, IndexError):
                continue
        return out

    def corpus(self) -> dict:
        m = self.root / "data/vision/shapes/manifest.json"
        if not m.is_file():
            return {"ready": False}
        try:
            n = len(json.loads(m.read_text()).get("captions") or [])
        except (OSError, ValueError):
            n = None
        return {"ready": True, "dir": "data/vision/shapes", "pictures": n,
                "holdout": (self.root / "data/vision/shapes-holdout/manifest.json").is_file(),
                "scenes": (self.root / "data/vision/scenes64k/manifest.json").is_file()}

    def overview(self) -> dict:
        codes = sorted(str(p.parent.relative_to(self.root))
                       for p in self.root.glob("data/pictures/*/meta.json"))
        return finite({"checkpoints": self.checkpoints(), "reports": self.reports(),
                       "generators": self.generators(), "gen_reports": self.gen_reports(),
                       "clips": self.clips(), "clip_reports": self.clip_reports(),
                       "coco_reports": self.coco_reports(),
                       "video_reports": self.video_reports(),
                       "videos": self.video_corpus(),
                       "bounce_reports": self.bounce_reports(),
                       "rollouts": self.rollouts(),
                       "rollout_checks": self.rollout_checks(),
                       "dynamics_checks": self.dynamics_checks(),
                       "bounces": self.bounce_corpus(),
                       "photo_coders": self.photo_coders(),
                       "coco": {"train": (self.root / "data/vision/coco64/manifest.json").is_file(),
                                "val": (self.root / "data/vision/coco64-val/manifest.json").is_file()},
                       "coders": [c["rel"] for c in self.coders()],
                       "codes": codes, "corpus": self.corpus(), "jobs": self.jobs.status()})

    def _load(self, name: str) -> dict:
        if not _NAME.match(name or ""):
            raise PicturesError(f"not a picture report: {name!r}")
        path = self.root / RESULTS / name
        if not path.is_file():
            raise PicturesError(f"no such report: {name}")
        return json.loads(path.read_text())

    def report(self, name: str) -> dict:
        """One report, with its gallery PNGs inlined. Each gallery path is re-checked to sit
        inside `logs/pictures/` before it is read, whatever the JSON says."""
        d = self._load(name)
        base = (self.root / RESULTS).resolve()
        pics = []
        for rel in d.get("gallery") or []:
            p = (base / rel).resolve()
            if base not in p.parents or p.suffix not in (".png", ".gif") or not p.is_file():
                continue
            mime = "image/gif" if p.suffix == ".gif" else "image/png"
            pics.append(f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode())
        d["gallery_png"] = pics
        return finite(d)

    def compare(self, a: str, b: str) -> dict:
        from ..pictures.measure import compare
        x, y = self._load(a), self._load(b)
        if a.startswith("bounce-") or b.startswith("bounce-"):
            return self._bounce_compare(a, b, x, y)
        if a.startswith("video-") or b.startswith("video-"):
            return self._video_compare(a, b, x, y)
        if a.startswith("gen-") or b.startswith("gen-"):
            return self._gen_compare(a, b, x, y)
        out = {"a": a, "b": b, "rows": []}
        try:
            out["rows"].append({"set": "val pictures", **compare(x, y)})
            if x.get("holdout") and y.get("holdout"):
                out["rows"].append({"set": "held-out combination",
                                    **compare(x["holdout"], y["holdout"])})
        except ValueError as e:
            raise PicturesError(str(e)) from e
        out["command"] = f"python -m aksharallm.pictures compare {RESULTS}/{a} {RESULTS}/{b}"
        return finite(out)

    def _video_compare(self, a: str, b: str, x: dict, y: dict) -> dict:
        from ..pictures.video import compare
        if not (a.startswith("video-") and b.startswith("video-")):
            raise PicturesError("pair two video reports")
        try:
            parts = compare(x, y, by_fact=x.get("phrasing") != y.get("phrasing"))
        except ValueError as e:
            raise PicturesError(str(e)) from e
        flag = " --by-fact" if x.get("phrasing") != y.get("phrasing") else ""
        return finite({"a": a, "b": b,
                       "rows": [{"set": "seen captions" if k == "seen" else f"held out: {k}", **v}
                                for k, v in parts.items()],
                       "command": f"python -m aksharallm.pictures video-compare "
                                  f"{RESULTS}/{a} {RESULTS}/{b}{flag}"})

    def _bounce_compare(self, a: str, b: str, x: dict, y: dict) -> dict:
        from ..pictures.bounce import compare
        if not (a.startswith("bounce-") and b.startswith("bounce-")):
            raise PicturesError("pair two bounce reports")
        try:
            parts = compare(x, y)
        except ValueError as e:
            raise PicturesError(str(e)) from e
        return finite({"a": a, "b": b,
                       "rows": [{"set": k if k.startswith("seen") else f"held out: {k}", **v}
                                for k, v in parts.items()],
                       "command": f"python -m aksharallm.pictures bounce-compare "
                                  f"{RESULTS}/{a} {RESULTS}/{b}"})

    def video_draw(self, spec: dict) -> dict:
        """G5: draw one sentence as clips, inline on the CPU, each judged frame by frame.
        Returned as looping GIFs. The model stays loaded between calls."""
        import io

        from PIL import Image

        from ..pictures.__main__ import _video_fact
        from ..pictures.flow import draw, load_flow
        from ..pictures.train import load_coder
        from ..pictures.video import held_out, judge_clip
        rel = str(spec.get("checkpoint") or "")
        if rel not in {g["rel"] for g in self.generators() if g["kind"] == "G5"}:
            raise PicturesError(f"not a video model (G5): {rel!r}")
        caption = " ".join(str(spec.get("caption") or "").lower().split())
        if not caption or len(caption) > 120:
            raise PicturesError("write a sentence of up to 120 characters")
        n = int(spec.get("n") or 4)
        guidance = float(spec.get("guidance") if spec.get("guidance") is not None else 1.0)
        seed = int(spec.get("seed") or 0)
        if not 1 <= n <= 8 or not 0 <= guidance <= 10:
            raise PicturesError("clips 1–8, guidance 0–10")
        cache = getattr(self, "_g5", None)
        if not cache or cache[0] != rel:
            model, fc, blob = load_flow(self.root / rel, "cpu", self.root)
            coder, _ = load_coder(self.root / fc.tokenizer, "cpu")
            self._g5 = cache = (rel, model, coder, blob)
        _, model, coder, blob = cache
        clips = draw(model, [caption] * n, guidance=guidance, seed=seed, device="cpu",
                     tokenizer=coder)
        want = _video_fact(caption)
        out = []
        for c in clips:
            buf = io.BytesIO()
            frames = [Image.fromarray(f.repeat(3, 0).repeat(3, 1)) for f in c]
            frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:],
                           duration=150, loop=0)
            v = judge_clip(c, want) if want else None
            out.append({"gif": "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode(),
                        "ok": None if v is None else bool(v["all"]),
                        "motion": (v or {}).get("read_motion"),
                        "steady": None if v is None else v["steady"]})
        g = f"{guidance:g}"
        return finite({"caption": caption, "step": blob.get("step"), "clips": out,
                       "agree": sum(bool(x["ok"]) for x in out) if want else None,
                       "judged_as": want, "held_out": bool(want) and held_out(want) is not None,
                       "command": f'python -m aksharallm.pictures video-draw {rel} "{caption}" '
                                  f"--n {n} --guidance {g} --seed {seed}"})

    def _gen_compare(self, a: str, b: str, x: dict, y: dict) -> dict:
        from ..pictures.score import compare
        if not (a.startswith("gen-") and b.startswith("gen-")):
            raise PicturesError("pair two G1 reports, or two tokenizer reports, not one of each")
        try:
            parts = compare(x, y)
        except ValueError as e:
            raise PicturesError(str(e)) from e
        names = {"seen": "seen captions", "held_out": "held-out captions (purple triangles)"}
        return finite({"a": a, "b": b,
                       "rows": [{"set": names[k], **v} for k, v in parts.items()],
                       "command": f"python -m aksharallm.pictures gen-compare "
                                  f"{RESULTS}/{a} {RESULTS}/{b}"})

    def draw(self, spec: dict) -> dict:
        """Draw pictures for one caption, inline on the CPU, each read back by the reader.
        The model stays loaded between calls (keyed by checkpoint), like the Interp tab's."""
        import io

        from PIL import Image

        from ..pictures.codes import fact_of, word_ids
        from ..pictures.reader import judge
        from ..pictures.scenes import held_out
        rel = str(spec.get("checkpoint") or "")
        if rel not in {g["rel"] for g in self.generators() if g["kind"] not in ("G5", "G5b")}:
            raise PicturesError(f"not a drawing model for still pictures (G1-G4): {rel!r}")
        caption = " ".join(str(spec.get("caption") or "").lower().split())
        kind = next((g["kind"] for g in self.generators() if g["rel"] == rel), "G1")
        if kind == "G4":
            # A sentence, read by the model's text encoder. Judged only if a count, a colour
            # and a shape can be found in it (fact_from_text); otherwise shown, not scored.
            if not caption or len(caption) > 120:
                raise PicturesError("write a sentence of up to 120 characters")
        else:
            try:
                word_ids(caption)
            except ValueError as e:
                raise PicturesError(str(e)) from e
        n = int(spec.get("n") or 8)
        guidance = float(spec.get("guidance") if spec.get("guidance") is not None else 3.0)
        seed = int(spec.get("seed") or 0)
        if not 1 <= n <= 32 or not 0 <= guidance <= 10:
            raise PicturesError("pictures 1–32, guidance 0–10")
        cache = getattr(self, "_g1", None)
        if not cache or cache[0] != rel:
            from ..pictures.drawer import load_drawer
            self._g1 = cache = (rel, load_drawer(self.root / rel, self.root, "cpu"))
        d = cache[1]
        pics = d.draw([caption] * n, guidance=guidance, seed=seed)
        from ..pictures.phrases import fact_from_text
        want = fact_from_text(caption) if kind == "G4" else fact_of(caption)
        if want and d.corpus_kind() == "shapes":
            # a shapes model never drew size or place: judge it on what it can say
            want = {k: want[k] for k in ("count", "colour", "shape")}
        out = []
        for img in pics:
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="PNG")
            if want is None:
                from ..pictures.reader import read
                out.append({"png": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                            "ok": None, "read": read(img)})
                continue
            v = judge(img, want)
            out.append({"png": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                        "ok": bool(v["all"]), "read": v["read"]})
        g = f"{guidance:g}"
        return finite({"caption": caption, "step": d.step, "kind": d.kind, "pictures": out,
                       "agree": (sum(bool(p["ok"]) for p in out) if want else None),
                       "judged_as": want,
                       "held_out": bool(want) and held_out(want) is not None,
                       "command": f'python -m aksharallm.pictures draw {rel} "{caption}" '
                                  f"--n {n} --guidance {g} --seed {seed}"})

    def start(self, spec: dict) -> dict:
        kind = spec.get("kind")
        if kind == "gen-report":
            rel = str(spec.get("checkpoint") or "")
            if rel not in {g["rel"] for g in self.generators() if g["kind"] not in ("G5", "G5b")}:
                raise JobError(f"not a drawing model for still pictures (G1-G4): {rel!r}")
            k = int(spec.get("k") or 8)
            guidance = float(spec.get("guidance") if spec.get("guidance") is not None else 3.0)
            if not 1 <= k <= 32 or not 0 <= guidance <= 10:
                raise JobError("pictures per caption 1–32, guidance 0–10")
            argv = ["gen-report", rel, "--k", str(k), "--guidance", f"{guidance:g}",
                    "--device", "cpu"]
            clip = str(spec.get("clip") or "")
            if clip:
                if clip not in {c["rel"] for c in self.clips()}:
                    raise JobError(f"not a contrastive model checkpoint: {clip!r}")
                argv += ["--clip", clip]
            return self.jobs.start(argv, f"G1 report on {rel}, {k} per caption, guidance {guidance:g}"
                                   + (", scored by our contrastive model too" if clip else ""))
        if kind == "clip-report":
            rel = str(spec.get("checkpoint") or "")
            if rel not in {c["rel"] for c in self.clips()}:
                raise JobError(f"not a contrastive model checkpoint: {rel!r}")
            argv = ["clip-report", rel, "--device", "cpu"]
            through = str(spec.get("through") or "")
            if through:
                coders = {c["rel"] for c in self.coders()}
                if through not in coders:
                    raise JobError(f"not a picture coder: {through!r}")
                argv += ["--through", through]
            return self.jobs.start(argv, f"our contrastive model {rel} beside the reader"
                                   + (f", pictures through {through}" if through else ""))
        if kind == "coco-report":
            rel = str(spec.get("checkpoint") or "")
            if rel not in {g["rel"] for g in self.generators() if g.get("corpus_kind") == "coco"}:
                raise JobError(f"not a photo-drawing model (G4c): {rel!r}")
            clip = str(spec.get("clip") or "")
            if clip not in {c["rel"] for c in self.clips()}:
                raise JobError(f"not a contrastive model checkpoint: {clip!r}")
            n = int(spec.get("n") or 200)
            guidance = float(spec.get("guidance") if spec.get("guidance") is not None else 3.0)
            if not 20 <= n <= 5000 or not 0 <= guidance <= 10:
                raise JobError("captions 20–5,000, guidance 0–10")
            return self.jobs.start(["coco-report", rel, "--clip", clip, "--n", str(n),
                                    "--guidance", f"{guidance:g}", "--device", "cpu"],
                                   f"photo report on {rel}, {n} captions, guidance {guidance:g}")
        if kind == "ae-report":
            rel = str(spec.get("checkpoint") or "")
            if rel not in {c["rel"] for c in self.photo_coders()}:
                raise JobError(f"not a photo autoencoder: {rel!r}")
            clip = str(spec.get("clip") or "")
            if clip not in {c["rel"] for c in self.clips()}:
                raise JobError(f"not a contrastive model checkpoint: {clip!r}")
            n = int(spec.get("n") or 1000)
            if not 20 <= n <= 5000:
                raise JobError("photos 20–5,000")
            return self.jobs.start(["ae-report", rel, "--clip", clip, "--n", str(n),
                                    "--device", "cpu"],
                                   f"how sharp is {rel}: {n} val photos through it")
        if kind == "clip-calibrate":
            rel = str(spec.get("checkpoint") or "")
            if rel not in {c["rel"] for c in self.clips()}:
                raise JobError(f"not a contrastive model checkpoint: {rel!r}")
            return self.jobs.start(["clip-calibrate", rel, "--device", "cpu"],
                                   f"measure the none-fits floor of {rel} on clean originals")
        if kind == "video-report":
            rel = str(spec.get("checkpoint") or "")
            if rel not in {g["rel"] for g in self.generators() if g["kind"] == "G5"}:
                raise JobError(f"not a video model (G5): {rel!r}")
            from ..pictures.video import HELD_OUT_PHRASINGS, TRAIN
            k = int(spec.get("k") or 4)
            guidance = float(spec.get("guidance") if spec.get("guidance") is not None else 1.0)
            phrasing = str(spec.get("phrasing") or "canonical")
            if not 1 <= k <= 32 or not 0 <= guidance <= 10:
                raise JobError("clips per caption 1–32, guidance 0–10")
            if phrasing not in {*TRAIN, *HELD_OUT_PHRASINGS}:
                raise JobError(f"no phrasing {phrasing!r}")
            return self.jobs.start(["video-report", rel, "--k", str(k), "--guidance", f"{guidance:g}",
                                    "--phrasing", phrasing, "--device", "cpu"],
                                   f"G5 report on {rel}, {k} clips per caption, guidance {guidance:g}"
                                   + ("" if phrasing == "canonical" else f", phrased '{phrasing}'"))
        if kind == "videos":
            return self.jobs.start(["videos"], "write the moving-shapes corpus (seconds)")
        if kind == "bounce-report":
            rel = str(spec.get("checkpoint") or "")
            if rel not in {g["rel"] for g in self.generators() if g["kind"] == "G5b"}:
                raise JobError(f"not a bouncing-shapes model (G5b): {rel!r}")
            guidance = float(spec.get("guidance") if spec.get("guidance") is not None else 1.0)
            if not 0 <= guidance <= 10:
                raise JobError("guidance 0–10")
            argv = ["bounce-report", rel, "--guidance", f"{guidance:g}", "--device", "cpu"]
            world = spec.get("world") or None
            if world not in (None, "bounce", "collide", "collide-angle"):
                raise JobError("world: bounce, collide or collide-angle")
            if world:
                argv += ["--world", world]
            frm = spec.get("judge_from")
            if frm not in (None, "", 0):
                if not 2 <= int(frm) <= 8:
                    raise JobError("judge from frame 2–8")
                argv += ["--judge-from", str(int(frm))]
            draws = int(spec.get("draws") or 1)
            if not 1 <= draws <= 16:
                raise JobError("draws per clip 1–16")
            if draws > 1:
                argv += ["--draws", str(draws)]
            roll = str(spec.get("rollout") or "")
            if roll:
                if roll not in {r["run"] for r in self.rollouts()}:
                    raise JobError(f"no rollout run {roll!r}")
                if draws > 1:
                    raise JobError("drawing from a rollout is one draw per clip")
                argv += ["--state-from", "rollout", "--rollout", roll]
            return self.jobs.start(argv, f"G5b report on {rel}: 1,140 test clips predicted from "
                                         f"their given frames, guidance {guidance:g}"
                                         + (f", each drawn {draws} times (the sampler's noise "
                                            f"against the model's belief; {draws}x one report)"
                                            if draws > 1 else "")
                                         + (f", judged from frame {int(frm)}" if frm else "")
                                         + (f", {world} world" if world else "")
                                         + (f", drawn from the numbers {roll} carries forward"
                                            if roll else ""))
        if kind == "rollout-check":
            run = str(spec.get("rollout") or "")
            if run not in {r["run"] for r in self.rollouts()}:
                raise JobError(f"no rollout run {run!r}")
            return self.jobs.start(["rollout-check", run, "--device", "cpu"],
                                   f"score each half of {run}: reader and dynamics, apart "
                                   "(1,140 collide clips, numbers only)")
        if kind == "dynamics-check":
            run = str(spec.get("rollout") or "")
            if run not in {r["run"] for r in self.rollouts()}:
                raise JobError(f"no rollout run {run!r}")
            return self.jobs.start(["dynamics-check", run, "--device", "cpu"],
                                   f"where {run}'s dynamics loses: before a collision, at it, or "
                                   "after (900 clips from the true state, ~2 min on the CPU)")
        if kind in ("bounces", "bounce-read") and spec.get("world") not in (None, "", "bounce", "collide", "collide-angle"):
            raise JobError("world: bounce, collide or collide-angle")
        world = spec.get("world") or "bounce"
        if kind == "bounces":
            return self.jobs.start(["bounces", "--world", world],
                                   f"write the {'bouncing' if world == 'bounce' else world}"
                                   "-shapes corpus" + (" (~5 min)" if world == "bounce" else " (~15 min)"))
        if kind == "bounce-read":
            through = str(spec.get("through") or "")
            argv = ["bounce-read", "--world", world]
            if through:
                if through not in {c["rel"] for c in self.coders()}:
                    raise JobError(f"not a picture coder: {through!r}")
                argv += ["--through", through]
            return self.jobs.start(argv, "the judge on the 1,140 true test clips (must be 100%)"
                                   + (f", through {through}" if through else ""))
        if kind == "video-read":
            through = str(spec.get("through") or "")
            argv = ["video-read", "--n", "500"]
            if through:
                if through not in {c["rel"] for c in self.coders()}:
                    raise JobError(f"not a picture coder: {through!r}")
                argv += ["--through", through]
            return self.jobs.start(argv, "the reader on 500 original clips (must be 100%)"
                                   + (f", through {through}" if through else ""))
        if kind == "scenes":
            return self.jobs.start(["scenes"], "render the scenes corpus (size and place, ~20 s)")
        if kind == "codes":
            rel = str(spec.get("checkpoint") or "")
            if rel not in {c["rel"] for c in self.checkpoints()}:
                raise JobError(f"not a picture tokenizer checkpoint: {rel!r}")
            books = int(spec.get("books") or 2)
            run = Path(rel).parent.name
            return self.jobs.start(["codes", rel, "--books", str(books),
                                    "--out", f"data/pictures/codes-{run}"],
                                   f"encode the corpus with {rel}, {books} codebooks")
        if kind == "report":
            rel = str(spec.get("checkpoint") or "")
            if rel not in {c["rel"] for c in self.checkpoints()}:
                raise JobError(f"not a picture tokenizer checkpoint: {rel!r}")
            n = int(spec.get("n") or 256)
            if not 16 <= n <= 2048:
                raise JobError("pictures must be between 16 and 2,048")
            # Always the CPU from the browser: a report is a 4.5M-parameter conv net over a few
            # hundred 64x64 pictures (seconds), and a button must never be what puts work on
            # a card someone else is using. The night queue passes --device cuda itself.
            return self.jobs.start(["report", rel, "--n", str(n), "--device", "cpu"],
                                   f"report on {rel}, {n} pictures")
        if kind == "read":
            return self.jobs.start(["read"], "the reader on the corpus (must be 100%)")
        raise JobError(f"unknown job {kind!r}")
