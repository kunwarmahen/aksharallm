"""G5, short videos of moving shapes: the corpus, the clip judge, the flow model over frames,
the latents, the trainer and paired reports.

What could be quietly wrong: a motion read with the image's y axis upside down (every "up" clip
would score as "down" and the model would be blamed); a judge that looks at one frame and
misses a shape that vanishes or changes colour half way; shapes whose path leaves the frame (a
truncated shape changes its fill and the reader its verdict); a model with no idea which frame
a patch is in (it could not tell left from right in time, and the loss would still fall); and
two reports paired across different draws. Each has an exact test.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn as nn

from aksharallm.pictures.flow import FlowConfig, FlowModel, flow_loss, sample
from aksharallm.pictures.video import (FRAMES, HELD_OUT, MOTIONS, RADIUS, all_facts, compare,
                                       held_out, judge_clip, judge_clips, phrase, render_clip,
                                       start_positions, videos_corpus)


def test_the_reader_reads_every_original_clip_right_and_motion_the_right_way_up():
    """The positive control: if the reader is wrong on the corpus, every score is wrong."""
    for f in all_facts():
        for seed in range(3):
            r = judge_clip(render_clip(f, seed), f)
            assert r["all"] and r["steady"] == 1.0, (f, seed, r)
    up = {"count": 1, "colour": "red", "shape": "square", "motion": "up"}
    assert judge_clip(render_clip(up, 0), up)["read_motion"] == "up"
    # played backwards, a clip moving left moves right
    left = {"count": 2, "colour": "blue", "shape": "circle", "motion": "left"}
    assert judge_clip(render_clip(left, 1)[::-1], left)["read_motion"] == "right"


def test_a_clip_that_stands_still_loses_a_shape_or_changes_colour_fails():
    f = {"count": 2, "colour": "green", "shape": "triangle", "motion": "right"}
    clip = render_clip(f, 4)
    still = np.repeat(clip[:1], FRAMES, 0)
    r = judge_clip(still, f)
    assert r["read_motion"] == "still" and not r["all"] and r["count"]
    lost = clip.copy()
    lost[3] = lost[3, 0, 0]                                  # one frame of background only
    r = judge_clip(lost, f)
    assert not r["count"] and not r["all"] and r["steady"] == pytest.approx(7 / 8)
    recoloured = clip.copy()
    m = (recoloured[5] != recoloured[5, 0, 0]).any(-1)
    recoloured[5][m] = (220, 40, 40)                         # red for one frame
    r = judge_clip(recoloured, f)
    assert not r["colour"] and r["count"] and r["motion"]


def test_paths_stay_inside_the_frame_and_shapes_never_touch():
    for f in all_facts()[::7]:
        for seed in range(5):
            pts = start_positions(f, seed)
            dy, dx = {"left": (0, -1), "right": (0, 1), "up": (-1, 0), "down": (1, 0)}[f["motion"]]
            for t in (0, FRAMES - 1):
                p = pts + np.array([dy, dx]) * 3.0 * t
                assert (p - RADIUS >= 0).all() and (p + RADIUS <= 63).all()
            if len(pts) > 1:
                d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))[np.triu_indices(len(pts), 1)]
                assert d.min() > 2 * RADIUS


def test_the_corpus_never_holds_a_held_out_combination(tmp_path):
    man = videos_corpus(tmp_path / "v", n_clips=600, progress=None)
    assert not any(held_out(f) for f in man.facts)
    assert {f["motion"] for f in man.facts} == set(MOTIONS)
    held = [f for f in all_facts() if held_out(f)]
    assert len(held) == 3 * 4 + 3 * 5 and set(map(held_out, held)) == set(HELD_OUT)
    # circles DO move up... nowhere; but circles move every other way and squares move up
    assert any(f["shape"] == "circle" and f["motion"] == "left" for f in man.facts)
    assert any(f["shape"] == "square" and f["motion"] == "up" for f in man.facts)
    assert phrase(held[0], "going").endswith("going " + held[0]["motion"])
    from aksharallm.pictures.video import phrased
    said = phrased(all_facts() * 20, np.random.default_rng(0))
    assert not any(" going " in x for x in said) and len(set(said)) > 500


def tiny_fc(**kw) -> FlowConfig:
    return FlowConfig(**({"image_size": 8, "patch": 2, "channels": 4, "d_model": 32,
                          "n_layers": 2, "n_heads": 2, "sample_steps": 2} | kw))


def test_the_frame_embedding_tells_the_model_which_frame_a_patch_is_in():
    """Reversing a clip's frames must not simply reverse the model's output, or "moving left"
    and "moving right" are the same clip to it. Without the frame embedding only RoPE's place in
    the flattened sequence is left, and at initialisation (near-uniform attention) that barely
    separates them: the output is the reversed output to within ~1e-4."""
    torch.manual_seed(0)
    with torch.no_grad():
        m = FlowModel(tiny_fc(frames=4)).eval()
        nn.init.normal_(m.out.weight, std=0.5)
        x, t = torch.randn(2, 4, 4, 8, 8), torch.tensor([0.4, 0.4])
        words = torch.tensor([[2, 3, 4], [2, 3, 4]])
        v = m(x, t, words)
        assert v.shape == x.shape
        with_frames = float((m(x.flip(1), t, words) - v.flip(1)).abs().max())
        m.frame_emb.weight.zero_()                 # the mutant: no frame embedding
        without = float((m(x.flip(1), t, words) - m(x, t, words).flip(1)).abs().max())
    assert with_frames > 0.05 and without < 1e-2 and with_frames > 50 * without


def test_a_still_model_builds_no_frame_embedding_so_old_checkpoints_load():
    m = FlowModel(tiny_fc())
    assert m.frame_emb is None and not any("frame_emb" in k for k in m.state_dict())


def test_the_loss_and_the_sampler_take_clips():
    torch.manual_seed(0)
    m = FlowModel(tiny_fc(frames=3))
    x1 = torch.randn(2, 3, 4, 8, 8)
    words = torch.tensor([[2, 3, 4], [2, 3, 4]])
    assert flow_loss(m, x1, words).dim() == 0

    class Oracle(nn.Module):
        """The true velocity for one known clip: the loss must be zero."""
        def __init__(self, fc):
            super().__init__()
            self.fc = fc

        def forward(self, x_t, t, w):
            tt = t.view(-1, 1, 1, 1, 1)
            return (x1 - x_t) / (1 - tt)
    o = Oracle(m.fc)
    assert float(flow_loss(o, x1, words)) < 1e-8
    out = sample(m, ["two red circles"] * 2, steps=2, device="cpu")
    assert out.shape == (2, 3, 4, 8, 8)


def _tiny_ae(root):
    from aksharallm.pictures.autoencoder import AEConfig, PictureAutoencoder
    torch.manual_seed(0)
    ac = AEConfig(image_size=64, channels=[4, 4, 4], latent_dim=2)
    ae = PictureAutoencoder(ac).eval()
    (root / "checkpoints/ae").mkdir(parents=True, exist_ok=True)
    torch.save({"model": ae.state_dict(), "autoencoder": asdict(ac), "stage": "autoencoder",
                "step": 1}, root / "checkpoints/ae/ckpt_best.pt")
    return root / "checkpoints/ae/ckpt_best.pt"


def test_clip_latents_are_every_frame_normalised_on_the_training_clips(tmp_path):
    from aksharallm.pictures.video import VideoLatentDataset, encode_video_latents
    from aksharallm.pictures.video import VideoManifest, caption_of
    ae = _tiny_ae(tmp_path)
    # training clips and val clips that look different, so "statistics of the training clips"
    # and "statistics of all clips" are different numbers
    facts = ([{"count": 1, "colour": "red", "shape": "square", "motion": "left"}] * 30
             + [{"count": 3, "colour": "yellow", "shape": "circle", "motion": "down"}] * 10)
    (tmp_path / "v").mkdir()
    VideoManifest(size=64, frames=FRAMES, facts=facts, seeds=list(range(40)),
                  captions=[caption_of(f) for f in facts]).save(tmp_path / "v" / "manifest.json")
    meta = encode_video_latents(ae, tmp_path / "v", tmp_path / "lat", batch=16, val_frac=0.25,
                                progress=None)
    assert meta["shape"] == [FRAMES, 2, 8, 8]
    z = np.load(tmp_path / "lat" / "latents.npy").astype(np.float32)
    assert z.shape == (40, FRAMES, 2, 8, 8)
    # the statistics are the TRAINING clips' (the first 30), not all 40: recompute both
    from aksharallm.pictures.train import load_coder
    from aksharallm.vision.image import to_tensor
    coder, _ = load_coder(ae)
    man = VideoManifest.load(tmp_path / "v" / "manifest.json")
    raw = torch.stack([coder.latent(torch.from_numpy(to_tensor(man.clip(i)))) for i in range(40)])
    train_mean, all_mean = raw[:30].mean(dim=(0, 1, 3, 4)), raw.mean(dim=(0, 1, 3, 4))
    assert (train_mean - all_mean).abs().max() > 3e-4             # the check can tell them apart
    assert torch.allclose(torch.tensor(meta["mean"]), train_mean, atol=3e-5)
    train = z[:30]
    assert np.abs(train.std(axis=(0, 1, 3, 4)) - 1).max() < 1e-2
    ds = VideoLatentDataset(tmp_path / "lat", split="val", val_frac=0.25, seed=0)
    assert ds.index == list(range(30, 40))
    x, caps = ds.batch(3)
    assert x.shape == (3, FRAMES, 2, 8, 8) and all("three yellow circles" in c for c in caps)


class StubText:
    dim, max_len = 6, 5

    def encode(self, captions):
        out = torch.zeros(len(captions), self.max_len, self.dim)
        for i, c in enumerate(captions):
            for j, w in enumerate(c.split()[: self.max_len]):
                g = torch.Generator().manual_seed(sum(map(ord, w)))
                out[i, j] = torch.randn(self.dim, generator=g)
        return out


def test_the_trainer_trains_a_clip_model_and_judges_its_drawings(tmp_path, monkeypatch):
    import aksharallm.pictures.flow as flow
    from aksharallm.pictures.train_flow import main
    from aksharallm.pictures.video import encode_video_latents
    monkeypatch.setattr(flow, "TextEncoder_for", lambda fc, device="cpu", root=None: StubText())
    ae = _tiny_ae(tmp_path)
    videos_corpus(tmp_path / "v", n_clips=40, progress=None)
    encode_video_latents(ae, tmp_path / "v", tmp_path / "lat", batch=40, progress=None)
    cfg = tmp_path / "f.yaml"
    cfg.write_text(f"""
name: f
flow: {{space: latent, patch: 2, d_model: 32, n_layers: 1, n_heads: 2, sample_steps: 2,
        tokenizer: {ae}, text: stub, text_len: 5}}
data: {{corpus: {tmp_path / 'v'}, latents: {tmp_path / 'lat'}, codes: none}}
optim: {{lr: 1.0e-3, warmup_steps: 1}}
train: {{out_dir: {tmp_path / 'run'}, batch_size: 4, max_steps: 3, eval_every: 2, eval_batches: 1,
         sample_every: 0, sample_k: 1, ckpt_every: 0, log_every: 1}}
""")
    assert main([str(cfg)]) == 0
    blob = torch.load(tmp_path / "run" / "ckpt_last.pt", weights_only=False)
    assert blob["flow"]["frames"] == FRAMES and blob["flow"]["channels"] == 2
    log = [json.loads(x) for x in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    end = [r for r in log if r.get("event") == "session_end"][-1]
    assert set(end["score"]) >= {"seen_all", "held_out_all", "motion", "steady"}


def _report(correct, seed=0, k=2):
    facts = all_facts()
    return {"facts": facts, "captions": [phrase(f) for f in facts], "k": k, "seed": seed,
            "correct": correct}


def test_two_reports_pair_clip_by_clip_and_refuse_different_draws():
    n = len(all_facts()) * 2
    a = _report("0" * n)
    flips = ["0"] * n
    groups = [held_out(all_facts()[i // 2]) or "seen" for i in range(n)]
    first_held = groups.index("circles moving up")
    flips[0] = flips[1] = flips[first_held] = "1"
    c = compare(a, _report("".join(flips)))
    assert (c["seen"]["b_only"], c["seen"]["a_only"]) == (2, 0)
    assert c["circles moving up"]["b_only"] == 1 and c["purple triangles"]["b_only"] == 0
    with pytest.raises(ValueError, match="cannot be paired"):
        compare(a, _report("0" * n, seed=1))


def test_judge_clips_keeps_the_drawing_order_for_pairing():
    facts = all_facts()[:2]
    clips = np.stack([render_clip(facts[0], 0), render_clip(facts[0], 1)[::-1],
                      render_clip(facts[1], 0), render_clip(facts[1], 1)])
    r = judge_clips(facts, clips, 2)     # k = 2: clips 0-1 say fact 0, clips 2-3 fact 1
    assert r["correct"] == "1011"        # the second, played backwards, moves the wrong way


def test_a_sentence_names_count_colour_shape_and_motion():
    from aksharallm.pictures.__main__ import _video_fact
    assert _video_fact("watch two red circles move left") == {
        "count": 2, "colour": "red", "shape": "circle", "motion": "left"}
    assert _video_fact("two red circles") is None
    assert _video_fact("two red circles moving left and right") is None


def test_the_portal_lists_video_reports_inlines_their_gifs_and_pairs_them(tmp_path):
    from aksharallm.portal.jobs import JobError
    from aksharallm.portal.pictures import Pictures
    from aksharallm.pictures.video import write_gif
    out = tmp_path / "logs/pictures"
    (out / "v").mkdir(parents=True)
    write_gif(out / "v/clips-seen.gif", np.stack([render_clip(all_facts()[0], 0)]))
    n = len(all_facts()) * 2
    base = _report("1" * n) | {"run": "flow-v", "step": 9, "guidance": 1.0, "phrasing": "canonical",
                               "seen": {"all": 1.0, "motion": 1.0, "steady": 1.0, "n": 1},
                               "held_out": {k: {"all": 1.0} for k in HELD_OUT},
                               "gallery": ["v/clips-seen.gif"]}
    (out / "video-a.json").write_text(json.dumps(base))
    (out / "video-b.json").write_text(json.dumps(base | {"correct": "0" * n}))
    p = Pictures(tmp_path)
    assert sorted(r["name"] for r in p.video_reports()) == ["video-a.json", "video-b.json"]
    r = p.report("video-a.json")
    assert len(r["gallery_png"]) == 1 and r["gallery_png"][0].startswith("data:image/gif")
    c = p.compare("video-a.json", "video-b.json")
    assert c["rows"][0]["set"] == "seen captions" and c["rows"][0]["a_only"] > 0
    with pytest.raises(JobError, match="not a video model"):
        p.start({"kind": "video-report", "checkpoint": "checkpoints/tiny/ckpt_best.pt"})


def test_the_bigger_video_model_changes_only_the_transformers_size():
    """The counting comparison is only readable if the bigger arm changes nothing but the
    model: same clips, latents, caption reader, steps, batch and seed."""
    from aksharallm.config import config_to_dict
    from aksharallm.pictures.train_flow import load_flow_config

    def flat(name):
        d = config_to_dict(load_flow_config(f"configs/{name}.yaml"))
        d.pop("name")
        d["train"].pop("out_dir")
        return {f"{k}.{kk}": v for k, sub in d.items() for kk, v in sub.items()}
    a, b = flat("flow-video-shapes"), flat("flow-video-shapes-big")
    assert {k for k in a if a[k] != b[k]} == {"flow.d_model", "flow.n_layers", "flow.n_heads"}


def test_the_matched_compute_control_changes_only_the_number_of_steps():
    """The bigger model spent 2.1x the GPU time. The control is the first model given that
    time as steps; anything else changed would make the size-vs-compute question unreadable."""
    from aksharallm.config import config_to_dict
    from aksharallm.pictures.train_flow import load_flow_config

    def flat(name):
        d = config_to_dict(load_flow_config(f"configs/{name}.yaml"))
        d.pop("name")
        d["train"].pop("out_dir")
        return {f"{k}.{kk}": v for k, sub in d.items() for kk, v in sub.items()}
    a, b = flat("flow-video-shapes"), flat("flow-video-shapes-long")
    assert {k for k in a if a[k] != b[k]} == {"train.max_steps"}
    assert b["train.max_steps"] > 2 * a["train.max_steps"]
