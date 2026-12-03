"""G5b: bouncing shapes (pictures/bounce.py, docs/26 § "G5b: bouncing shapes").

The judge compares every drawn shape with where the simulator put it, so the simulator, the
judge and the two baselines are pinned first: a wall reflects, the top wall is the low row,
the true clip scores 100%, and a clip that ignores the bounce fails exactly where one happens.
Then the model: the given frames are held fixed while drawing and carry no loss.
"""

import numpy as np
import pytest
import torch

from aksharallm.pictures import bounce as B
from aksharallm.pictures.video import FRAMES


def test_a_shape_reflects_off_a_wall_and_keeps_its_speed():
    lo, hi = B._lo_hi()
    p0 = np.array([[lo + 1.0, 30.0]])
    v0 = np.array([[-4.0, 3.0]])                     # heading up (falling row) and right
    path, events = B.trajectory(p0, v0)
    assert path[:, :, 0].min() >= lo and path[:, :, 0].max() <= hi
    assert path[1, 0, 0] == pytest.approx(2 * lo - (lo + 1.0 - 4.0))      # mirrored at the wall
    assert path[2, 0, 0] > path[1, 0, 0]                                   # now going down
    assert events[0] == (1, 0, "top")                # rows grow downwards: low row = top wall
    steps = np.abs(np.diff(path, axis=0))
    assert np.allclose(steps[:, 0, 1], 3.0)          # the other axis never changes speed


def test_the_true_clip_scores_every_test_clip_right_and_the_baselines_say_what_it_means():
    items = B.test_set(n_seen=120, n_each=20)
    true = np.stack([B.render_bounce(it["fact"], it["seed"]) for it in items])
    r = B.score(items, true, true)
    assert r["seen"]["all"] == 1.0
    assert all(v["all"] == 1.0 for v in r["held_out"].values())
    # straight on is right exactly when nothing bounces in the predicted frames
    assert r["seen_straight"]["straight on"] == 1.0
    assert r["seen_bouncing"]["straight on"] < 0.1
    assert r["held_out"]["circles off the top"]["straight on"] == 0.0
    assert r["seen"]["frozen"] == 0.0


def _straight_on_clip(fact, seed):
    """The clip a model that never learned the bounce would draw: frames 1-2 true, then each
    shape at the velocity they show, through the wall and clipped by the frame."""
    from aksharallm.vision.image import _RENDER, COLOURS, IMAGE_SIZE
    from aksharallm.pictures.reader import BACKGROUND
    path, _ = B.trajectory(*B.start_state(fact["count"], seed))
    v = path[1] - path[0]
    out = np.full((FRAMES, IMAGE_SIZE, IMAGE_SIZE, 3), BACKGROUND, dtype=np.uint8)
    for t in range(FRAMES):
        pts = path[t] if t < B.CONTEXT else path[1] + v * (t - 1)
        for cy, cx in pts:
            out[t][_RENDER[fact["shape"]](IMAGE_SIZE, cy, cx, B.RADIUS)] = COLOURS[fact["colour"]]
    return out


def test_a_drawing_that_ignores_the_bounce_fails_where_it_bounces_and_only_there():
    """Drawn and judged from pixels, it agrees with the position-only baseline clip by clip
    (a bounce so shallow that sliding on stays within TOL is right for both), passes every
    clip that does not bounce, and fails nearly every clip that does."""
    items = B.test_set(n_seen=120, n_each=20)[:80]
    got = []
    for it in items:
        true = B.render_bounce(it["fact"], it["seed"])
        j = B.judge(_straight_on_clip(it["fact"], it["seed"]), true, it["fact"])
        assert j["all"] == B.baseline(it["fact"], it["seed"], "straight on"), it
        got.append((it["bounces"], j["all"]))
    assert all(ok for bounced, ok in got if not bounced)
    assert np.mean([ok for bounced, ok in got if bounced]) < 0.1


def test_the_corpus_holds_nothing_held_out_and_never_bounces_between_the_given_frames(tmp_path):
    man = B.bounce_corpus(tmp_path, n_clips=300, progress=None)
    for f, s in zip(man.facts, man.seeds):
        _, events = B.trajectory(*B.start_state(f["count"], s))
        assert B.held_out(f, events) is None
        assert not any(t < B.CONTEXT for t, _, _ in events)
    assert man.clip(0).shape == (FRAMES, 64, 64, 3)          # rendered through the G5 manifest


def test_every_held_out_circle_bounces_off_the_top_in_a_frame_it_must_predict():
    items = B.test_set(n_seen=30, n_each=30)
    for it in items:
        if it["group"] == "circles off the top":
            _, events = B.trajectory(*B.start_state(it["fact"]["count"], it["seed"]))
            assert any(t >= B.CONTEXT and w == "top" for t, _, w in events)
    assert B.test_set(n_seen=30, n_each=30) == items                     # fixed, so reports pair


def _model(context=2):
    from aksharallm.pictures.flow import FlowConfig, FlowModel
    fc = FlowConfig(space="latent", image_size=4, channels=2, patch=1, d_model=32, n_layers=1,
                    n_heads=2, frames=4, context_frames=context, latent_mean=[0, 0],
                    latent_std=[1, 1])
    return FlowModel(fc)


def test_the_given_frames_are_held_fixed_while_the_rest_is_drawn():
    from aksharallm.pictures.flow import sample
    torch.manual_seed(0)
    model = _model().eval()
    torch.nn.init.normal_(model.out.weight, std=0.5)          # a model that moves things
    ctx = torch.randn(3, 2, 2, 4, 4)
    x = sample(model, ["one red circle"] * 3, steps=4, context=ctx)   # 3-word model
    assert torch.equal(x[:, :2], ctx)
    assert not torch.allclose(x[:, 2:], torch.zeros_like(x[:, 2:]))
    with pytest.raises(ValueError):
        sample(model, ["one red circle"], steps=2)


def test_the_given_frames_carry_no_loss():
    """A model exactly right on the drawn frames and wrong on the given ones has zero loss."""
    from aksharallm.pictures.flow import flow_loss

    class Right(torch.nn.Module):
        def __init__(self, fc):
            super().__init__()
            self.fc = fc

        def forward(self, x_t, t, words):
            v = (x1 - x_t) / (1 - t.view(-1, 1, 1, 1, 1))       # the velocity to x1
            v = v.clone()
            v[:, :2] = 99.0                                     # nonsense on the given frames
            return v
    fc = _model().fc
    x1 = torch.randn(2, 4, 2, 4, 4)
    gen = torch.Generator().manual_seed(0)
    loss = flow_loss(Right(fc), x1, torch.zeros(2, 3, dtype=torch.long), gen)
    assert float(loss) < 1e-8


def test_a_model_that_draws_every_frame_builds_no_given_embedding():
    assert _model(context=0).given_emb is None
    assert _model(context=2).given_emb is not None


def test_two_reports_pair_only_on_the_same_clips():
    items = B.test_set(n_seen=6, n_each=2)
    a = {"items": items, "seed": 0, "correct": "1" * 6 + "0" * 4}
    b = {"items": items, "seed": 0, "correct": "0" * 6 + "1" * 4}
    r = B.compare(a, b)
    assert (r["seen"]["a_only"], r["seen"]["b_only"]) == (6, 0)
    assert r["purple triangles"]["b_only"] == 2
    with pytest.raises(ValueError):
        B.compare(a, {**b, "seed": 1})


def test_the_bounce_model_is_the_bigger_video_model_with_given_frames():
    from aksharallm.config import config_to_dict
    from aksharallm.pictures.train_flow import load_flow_config

    def flat(name):
        d = config_to_dict(load_flow_config(f"configs/{name}.yaml"))
        d.pop("name")
        d["train"].pop("out_dir")
        return {f"{k}.{kk}": v for k, sub in d.items() for kk, v in sub.items()}
    a, b = flat("flow-video-shapes-big"), flat("flow-bounce-shapes")
    assert {k for k in a if a[k] != b[k]} == {"flow.context_frames", "data.corpus", "data.latents"}


def test_the_portal_lists_bounce_reports_and_pairs_them(tmp_path):
    import json

    from aksharallm.portal.jobs import JobError
    from aksharallm.portal.pictures import Pictures
    items = B.test_set(n_seen=6, n_each=2)
    g = {"n": 1, "all": 1.0, "looks": 1.0, "where": 1.0, "median_error": 0.1,
         "straight on": 0.0, "frozen": 0.0}
    base = {"run": "flow-b", "step": 9, "guidance": 1.0, "seed": 0, "items": items, "tol": B.TOL,
            "context": 2, "seen": g, "seen_bouncing": g, "seen_straight": None,
            "held_out": {k: g for k in B.GROUPS}, "correct": "1" * len(items), "gallery": []}
    out = tmp_path / "logs/pictures"
    out.mkdir(parents=True)
    (out / "bounce-a.json").write_text(json.dumps(base))
    (out / "bounce-b.json").write_text(json.dumps(base | {"correct": "0" * len(items)}))
    p = Pictures(tmp_path)
    assert sorted(r["name"] for r in p.bounce_reports()) == ["bounce-a.json", "bounce-b.json"]
    assert p.report("bounce-a.json")["tol"] == B.TOL
    c = p.compare("bounce-a.json", "bounce-b.json")
    assert c["rows"][0]["set"] == "seen" and c["rows"][0]["a_only"] == 6
    assert "bounce-compare" in c["command"]
    with pytest.raises(JobError, match="not a bouncing-shapes model"):
        p.start({"kind": "bounce-report", "checkpoint": "checkpoints/tiny/ckpt_best.pt"})


def test_the_tolerance_curve_agrees_with_the_verdict_and_only_loosens():
    items = B.test_set(n_seen=120, n_each=20)[:60]
    true = np.stack([B.render_bounce(it["fact"], it["seed"]) for it in items])
    drawn = np.stack([_straight_on_clip(it["fact"], it["seed"]) for it in items])
    r = B.score(items, drawn, true)
    at = list(r["seen"]["all_at"].values())
    assert r["seen"]["all_at"][str(B.TOL)] == r["seen"]["all"]
    assert at == sorted(at) and at[-1] > at[0]       # sliding on is a few px off, not wildly
    assert len(r["worst"]) == len(items)
    assert all(w is None or w > B.TOL for w, c in zip(r["worst"], r["correct"]) if c == "0")


def test_three_given_frames_move_the_baselines_and_the_judged_frames_with_them():
    items = B.test_set(n_seen=120, n_each=20)[:80]
    true = np.stack([B.render_bounce(it["fact"], it["seed"]) for it in items])
    r3 = B.score(items, true, true, given=3)
    assert r3["seen"]["all"] == 1.0 and len(r3["seen"]["error_by_frame"]) == 5
    passed = []
    for it in items:
        _, events = B.trajectory(*B.start_state(it["fact"]["count"], it["seed"]))
        ok3 = B.baseline(it["fact"], it["seed"], "straight on", 3)
        if not any(t >= 2 for t, _, _ in events):
            assert ok3                    # frames 2-3 read a clean velocity, nothing bounces after
        if any(t >= 3 for t, _, _ in events):
            passed.append(ok3)
        # judging the same frames, the two-frame reading is right exactly where the three-frame
        # one is when nothing bounces from frame 2 on (same velocity, same last position)
        if not any(t >= 1 for t, _, _ in events):
            assert ok3 == B.baseline(it["fact"], it["seed"], "straight on", 2, 3)
    assert passed and np.mean(passed) < 0.2           # sliding on fails where it bounces
    with pytest.raises(ValueError, match="was given it"):
        B.score(items, true, true, given=3, start=2)


def test_reports_judged_on_different_frames_do_not_pair():
    items = B.test_set(n_seen=6, n_each=2)
    a = {"items": items, "seed": 0, "correct": "1" * 10, "context": 2, "judged_from": 2}
    with pytest.raises(ValueError, match="judge-from 4"):
        B.compare(a, a | {"context": 3, "judged_from": 3})
    B.compare(a | {"judged_from": 3}, a | {"context": 3, "judged_from": 3})


def test_a_paired_bouncing_row_counts_bounces_in_the_judged_frames():
    # The stored `bounces` flag is for frames 3-8; judged from frame 4, a clip whose only
    # bounce falls between frames 2 and 3 no longer bounces, and the row must not count it.
    items = B.test_set(n_seen=60, n_each=1)
    seen = [it for it in items if it["group"] == "seen"]
    from4 = sum(B.bounces_from(it, 3) for it in seen)
    assert from4 != sum(bool(it["bounces"]) for it in seen)     # the test can tell them apart
    r = {"items": items, "seed": 0, "correct": "1" * len(items), "context": 3, "judged_from": 3}
    assert B.compare(r, r)["seen, bouncing"]["n"] == from4


def test_each_more_frames_model_changes_one_key():
    from aksharallm.config import config_to_dict
    from aksharallm.pictures.train_flow import load_flow_config

    def flat(name):
        d = config_to_dict(load_flow_config(f"configs/{name}.yaml"))
        d.pop("name")
        d["train"].pop("out_dir")
        return {f"{k}.{kk}": v for k, sub in d.items() for kk, v in sub.items()}
    a, b = flat("flow-bounce-shapes"), flat("flow-bounce-shapes3")
    assert {k for k in a if a[k] != b[k]} == {"flow.context_frames"}
    c = flat("flow-bounce-shapes4")
    assert {k for k in b if b[k] != c[k]} == {"flow.context_frames"}
    assert (b["flow.context_frames"], c["flow.context_frames"]) == (3, 4)


def test_the_guess_reads_the_last_two_given_frames():
    path = np.array([[[0.0, 0.0]], [[1.0, 2.0]], [[3.0, 5.0]], [[0, 0]], [[0, 0]]])
    assert B.guess(path, "straight on", 2, 3).tolist() == [[3.0, 6.0]]     # (1,2) + 2 x (1,2)
    assert B.guess(path, "straight on", 3, 3).tolist() == [[5.0, 8.0]]     # (3,5) + (2,3)
    assert B.guess(path, "frozen", 3, 4).tolist() == [[3.0, 5.0]]


def test_a_frame_before_the_judged_ones_never_counts():
    it = B.test_set(n_seen=6, n_each=2)[0]
    true = B.render_bounce(it["fact"], it["seed"])
    drawn = true.copy()
    drawn[2] = drawn[0, 0, 0]                      # frame 3 blank: wrong for a two-frame model
    assert not B.judge(drawn, true, it["fact"])["all"]
    assert B.judge(drawn, true, it["fact"], start=3)["all"]
    r = B.score([it], drawn[None], true[None], given=2, start=3)
    assert r["seen"]["all"] == 1.0


# ---- G5c: collisions ------------------------------------------------------------------------

def test_a_head_on_collision_swaps_the_velocities_and_keeps_momentum_and_energy():
    # two equal shapes on one row, closing at 4 px a frame each: equal masses swap velocities
    p0 = np.array([[32.0, 16.0], [32.0, 48.0]])
    v0 = np.array([[0.0, 4.0], [0.0, -4.0]])
    path, events = B.trajectory(p0, v0, collide=True, frames=6)
    assert any(w == "shape" for _, _, w in events)
    assert np.all(np.diff(path[:, 0, 1])[-1] < 0) and np.all(np.diff(path[:, 1, 1])[-1] > 0)
    # a glancing one, away from the walls: momentum and energy are both kept
    p0 = np.array([[30.0, 22.0], [36.0, 42.0]])
    v0 = np.array([[1.0, 3.0], [-1.5, -2.0]])
    path, events = B.trajectory(p0, v0, collide=True, frames=5)
    assert [w for _, _, w in events] == ["shape", "shape"]
    v_end = path[-1] - path[-2]
    assert np.allclose(v_end.sum(0), v0.sum(0), atol=1e-9)
    assert np.isclose((v_end ** 2).sum(), (v0 ** 2).sum(), atol=1e-9)
    assert not np.allclose(v_end, v0)
    # and without collide the same start passes straight through (the bounce world, unchanged)
    path, events = B.trajectory(p0, v0, collide=False, frames=5)
    assert not events


def test_two_shapes_never_get_close_enough_to_touch_on_screen():
    items = B.test_set(n_seen=60, n_each=10, world="collide")
    for it in items:
        path, _ = B.path_of(it["fact"], it["seed"])
        d = np.sqrt(((path[:, :, None] - path[:, None]) ** 2).sum(-1)) + np.eye(path.shape[1])[None] * 1e9
        assert d.min() > 2 * 1.42 * B.RADIUS + 1          # two squares corner to corner, plus a pixel


def test_the_collide_test_set_is_clean_in_its_given_frames_and_judged_exactly():
    items = B.test_set(n_seen=60, n_each=10, world="collide")
    assert {it["group"] for it in items} == {"seen", "purple triangles", "triangles colliding"}
    for it in items:
        _, events = B.path_of(it["fact"], it["seed"])
        assert not any(t < B.CLEAN["collide"] for t, _, _ in events)
        assert it["fact"]["count"] >= 2
        if it["group"] == "triangles colliding":
            assert B.collides_from(it, B.CLEAN["collide"])
    true = np.stack([B.render_bounce(it["fact"], it["seed"]) for it in items])
    r = B.score(items, true, true, 3)
    assert r["world"] == "collide" and r["seen"]["all"] == 1.0
    assert all(v["all"] == 1.0 for v in r["held_out"].values())
    # walls only is the bounce world's physics: exact while the shapes stay apart, and wrong
    # on most clips where two meet, which is what makes it the baseline to beat
    assert r["seen_apart"]["walls only"] == 1.0
    assert r["seen_colliding"]["walls only"] < 0.3


def test_the_collide_corpus_holds_no_triangle_that_collides(tmp_path):
    man = B.bounce_corpus(tmp_path, n_clips=150, world="collide", progress=None)
    tri = 0
    for f, s in zip(man.facts, man.seeds):
        assert f["motion"] == "collide" and f["count"] >= 2
        assert (f["colour"], f["shape"]) != ("purple", "triangle")
        _, events = B.path_of(f, s)
        assert not any(t < B.CLEAN["collide"] for t, _, _ in events)
        if f["shape"] == "triangle":
            tri += 1
            assert not B.collides(events)
    assert tri > 0          # triangles are in training; only their collisions are not


def test_the_collide_model_changes_only_its_data():
    from aksharallm.config import config_to_dict
    from aksharallm.pictures.train_flow import load_flow_config

    def flat(name):
        d = config_to_dict(load_flow_config(f"configs/{name}.yaml"))
        d.pop("name")
        d["train"].pop("out_dir")
        return {f"{k}.{kk}": v for k, sub in d.items() for kk, v in sub.items()}
    a, b = flat("flow-bounce-shapes3"), flat("flow-collide-shapes")
    assert {k for k in a if a[k] != b[k]} == {"data.corpus", "data.latents"}


def test_a_pair_already_separating_inside_contact_distance_does_not_collide_again():
    # just after a collision two shapes are still closer than CONTACT for a sub-step or two;
    # only the approach test stops the pair swapping back and sticking together
    p0 = np.array([[32.0, 32.0 - B.CONTACT / 2 + 0.5], [32.0, 32.0 + B.CONTACT / 2 - 0.5]])
    v0 = np.array([[0.0, -3.0], [0.0, 3.0]])
    path, events = B.trajectory(p0, v0, collide=True, frames=3)
    assert not events
    assert np.allclose(path[-1] - path[-2], v0)


def test_following_the_collision_tells_the_physics_from_passing_through():
    items = [it for it in B.test_set(n_seen=60, n_each=0, world="collide")
             if B.collides_from(it, 3)][:12]
    true = np.stack([B.render_bounce(it["fact"], it["seed"]) for it in items])

    def passing(it):           # frames 1-3 true, then the shapes pass through each other
        path, _ = B.path_of(it["fact"], it["seed"])
        out = np.full_like(true[0], B.BACKGROUND)
        for t in range(FRAMES):
            pts = path[t] if t < 3 else B.guess(path, "walls only", 3, t)
            for cy, cx in pts:
                out[t][B._RENDER[it["fact"]["shape"]](64, cy, cx, B.RADIUS)] = B.COLOURS[it["fact"]["colour"]]
        return out
    through = np.stack([passing(it) for it in items])
    f_true = [x for it, d in zip(items, true) for x in B.follows(d, it, 3)]
    f_through = [x for it, d in zip(items, through) for x in B.follows(d, it, 3)]
    assert f_true and all(f_true)
    assert f_through and not any(f_through)
    r = B.score(items, true, true, 3)
    assert r["seen"]["follows"] == 1.0 and r["seen"]["follow_frames"] == len(f_true)
    assert "follows" not in B.score(B.test_set(n_seen=6, n_each=1), *(2 * [np.stack(
        [B.render_bounce(it["fact"], it["seed"]) for it in B.test_set(n_seen=6, n_each=1)])]))["seen"]


# ---- G5c: an angle held out -----------------------------------------------------------------

def test_a_collision_is_labelled_by_the_angle_of_contact():
    # one shape straight above another, closing: the line of centres is vertical
    path, ev = B.trajectory(np.array([[16.0, 32.0], [48.0, 32.0]]), np.array([[4.0, 0.0], [-4.0, 0.0]]),
                            collide=True, frames=6)
    assert {w for _, _, w in ev if w.startswith("shape")} == {"shape-v"}
    assert B.collides(ev) and B.collides_vertically(ev)
    # side by side: horizontal, an ordinary collision
    path, ev = B.trajectory(np.array([[32.0, 16.0], [32.0, 48.0]]), np.array([[0.0, 4.0], [0.0, -4.0]]),
                            collide=True, frames=6)
    assert {w for _, _, w in ev if w.startswith("shape")} == {"shape"}
    assert B.collides(ev) and not B.collides_vertically(ev)


def test_the_angle_corpus_holds_no_vertical_collision_and_every_shape_collides(tmp_path):
    man = B.bounce_corpus(tmp_path, n_clips=200, world="collide-angle", progress=None)
    collided_shapes = set()
    for f, s in zip(man.facts, man.seeds):
        assert f["motion"] == "collide-angle" and (f["colour"], f["shape"]) != ("purple", "triangle")
        _, ev = B.path_of(f, s)
        assert not B.collides_vertically(ev)
        if B.collides(ev):
            collided_shapes.add(f["shape"])
    assert collided_shapes == {"circle", "square", "triangle"}     # unlike the collide world
    items = B.test_set(n_seen=20, n_each=8, world="collide-angle")
    vert = [it for it in items if it["group"] == "vertical collisions"]
    assert vert and all(B.collides_vertically(B.path_of(it["fact"], it["seed"])[1], 3) for it in vert)


def test_the_angle_world_is_the_collide_world_s_physics():
    for it in B.test_set(n_seen=10, n_each=2, world="collide-angle"):
        same = dict(it["fact"], motion="collide")
        assert np.array_equal(B.path_of(it["fact"], it["seed"])[0], B.path_of(same, it["seed"])[0])


def test_the_collide_follow_ups_change_one_thing_each():
    from aksharallm.config import config_to_dict
    from aksharallm.pictures.train_flow import load_flow_config

    def flat(name):
        d = config_to_dict(load_flow_config(f"configs/{name}.yaml"))
        d.pop("name")
        d["train"].pop("out_dir")
        return {f"{k}.{kk}": v for k, sub in d.items() for kk, v in sub.items()}
    a = flat("flow-collide-shapes")
    b, c = flat("flow-collide-shapes-long"), flat("flow-collide-angle-shapes")
    assert {k for k in a if a[k] != b[k]} == {"train.max_steps"} and b["train.max_steps"] == 60000
    assert {k for k in a if a[k] != c[k]} == {"data.corpus", "data.latents"}
    d = flat("flow-collide-shapes-big")
    assert {k for k in a if a[k] != d[k]} == {"flow.d_model", "flow.n_heads"}
    assert d["flow.d_model"] // d["flow.n_heads"] == a["flow.d_model"] // a["flow.n_heads"]   # head size kept
    e = flat("flow-collide-shapes-192k")
    assert {k for k in a if a[k] != e[k]} == {"data.corpus", "data.latents"}
    assert "192k" in e["data.corpus"] and "192k" in e["data.latents"]


def test_the_simulator_from_pixels_says_what_the_frames_allow():
    # the exact physics started from the blob centres of the three given TRUE frames: far above
    # walls only where shapes meet, nearly perfect where they do not, and triangles (whose blob
    # centre is not their nominal centre) as readable as the rest once the offset is undone
    items = B.test_set(n_seen=200, n_each=40, world="collide")
    true = np.stack([B.render_bounce(it["fact"], it["seed"]) for it in items])
    r = B.score(items, true, true, 3)
    assert r["seen_colliding"]["from pixels"] >= 0.55 > 0.15 > r["seen_colliding"]["walls only"]
    assert r["seen_apart"]["from pixels"] >= 0.85
    assert r["held_out"]["triangles colliding"]["from pixels"] >= 0.35
    assert abs(B.centroid_offset("triangle")[0]) > 1 and not B.centroid_offset("circle").any()


# ---- several draws per clip: the sampler's noise against the model's belief -------------

def _clip_shifted(fact, seed, shift, start):
    """The true clip with every shape moved by `shift` (dy, dx) pixels in frames `start` on:
    a drawing whose position is off by exactly that much and is otherwise right."""
    from aksharallm.vision.image import _RENDER, COLOURS, IMAGE_SIZE
    from aksharallm.pictures.reader import BACKGROUND
    path, _ = B.path_of(fact, seed)
    out = np.full((FRAMES, IMAGE_SIZE, IMAGE_SIZE, 3), BACKGROUND, dtype=np.uint8)
    for t in range(FRAMES):
        for cy, cx in path[t] + (np.asarray(shift, float) if t >= start else 0.0):
            out[t][_RENDER[fact["shape"]](IMAGE_SIZE, cy, cx, B.RADIUS)] = COLOURS[fact["colour"]]
    return out


def _shifted_draws(items, shifts, start=B.CONTEXT):
    true = np.stack([B.render_bounce(it["fact"], it["seed"]) for it in items])
    return true, [np.stack([_clip_shifted(it["fact"], it["seed"], s, start) for it in items])
                  for s in shifts]


def test_one_draw_squared_is_bias_squared_plus_spread_squared():
    """`pool`'s decomposition is an identity, and the consensus is the draws' average."""
    rng = np.random.default_rng(0)
    truth = np.array([[20.0, 20.0], [40.0, 44.0]])
    draws = [truth + rng.normal(0, 2, truth.shape) + [1.5, -0.5] for _ in range(6)]
    draws = [d[::-1] if k % 2 == 0 else d for k, d in enumerate(draws)]  # draw 0 not in truth's order
    err, (single, bias, spread) = B.pool(draws, truth)
    assert single == pytest.approx(bias + spread)
    mean = np.mean([d[::-1] if k % 2 == 0 else d for k, d in enumerate(draws)], 0)
    assert err == pytest.approx(B.position_error(mean, truth))
    assert bias == pytest.approx(((mean - truth) ** 2).sum(-1).mean())
    assert B.pool([truth], truth) == (0.0, None)          # one draw has no spread to speak of
    assert B.pool([], truth)[0] == float("inf")


def test_draws_scattered_around_the_physics_agree_on_it_and_draws_wrong_together_do_not():
    """Noise: two draws 3 px either side each fail, their average is exact, and all of the
    miss is spread. Belief: two draws 3 px off the same way stay 3 px off, all of it bias."""
    items = B.test_set(n_seen=24, n_each=4)[:24]
    true, scattered = _shifted_draws(items, [(0, 3), (0, -3)])
    r = B.several(items, scattered, true)
    one = B.score(items, scattered[0], true)
    assert one["seen"]["all"] == 0.0 and r["seen"]["all"] == 1.0
    assert r["noise"]["seen"]["spread_share"] == pytest.approx(1.0, abs=0.02)
    assert r["best_of"]["seen"] == 0.0                     # no single draw was ever right
    true, together = _shifted_draws(items, [(0, 3), (0, 3)])
    r = B.several(items, together, true)
    assert r["seen"]["all"] == 0.0
    assert r["noise"]["seen"]["spread_share"] == pytest.approx(0.0, abs=0.02)
    true, mixed = _shifted_draws(items, [(0, 3), (0, 0)])
    assert B.several(items, mixed, true)["best_of"]["seen"] == 1.0      # one right draw is enough


def test_draw_zero_is_the_one_draw_report_and_every_draw_has_its_own_noise(monkeypatch):
    """`draws_report`'s first draw uses the report's own seed, so its one-draw report is the
    ordinary one and the consensus pairs with it clip by clip."""
    items = B.test_set(n_seen=6, n_each=1)
    true = np.stack([B.render_bounce(it["fact"], it["seed"]) for it in items])
    seeds = []

    def fake_draw(model, tok, its, *, seed, **kw):
        seeds.append(seed)
        return true, true
    monkeypatch.setattr(B, "draw_from", fake_draw)
    monkeypatch.setattr(B, "test_set", lambda *a, **k: items)
    model = type("M", (), {"fc": type("F", (), {"context_frames": B.CONTEXT})()})()
    rep, first, _, _ = B.draws_report(model, None, draws=3, seed=5)
    assert seeds == [5, 5 + B.DRAW_SEED, 5 + 2 * B.DRAW_SEED]
    assert first["correct"] == B.score(items, true, true)["correct"] == rep["correct"]
    assert first["seed"] == rep["seed"] == 5 and first["items"] == rep["items"]
    assert rep["draws"] == 3
    with pytest.raises(ValueError):
        B.draws_report(model, None, draws=1)


def test_the_portal_labels_a_consensus_report_and_passes_the_draws_on(tmp_path, monkeypatch):
    import json

    from aksharallm.portal.jobs import JobError
    from aksharallm.portal.pictures import Pictures
    out = tmp_path / "logs/pictures"
    out.mkdir(parents=True)
    g = {"n": 1, "all": 0.5}
    (out / "bounce-c.json").write_text(json.dumps({"seen": g, "seen_colliding": g, "draws": 8,
                                                   "world": "collide", "held_out": {}}))
    p = Pictures(tmp_path)
    assert p.bounce_reports()[0]["draws"] == 8
    rel = "checkpoints/flow-c/ckpt_best.pt"
    monkeypatch.setattr(p, "generators", lambda: [{"kind": "G5b", "rel": rel}])
    seen = []
    monkeypatch.setattr(p.jobs, "start", lambda argv, label: seen.append(argv) or {})
    p.start({"kind": "bounce-report", "checkpoint": rel, "draws": 8})
    assert seen[-1][-2:] == ["--draws", "8"]
    p.start({"kind": "bounce-report", "checkpoint": rel})
    assert "--draws" not in seen[-1]
    with pytest.raises(JobError, match="draws"):
        p.start({"kind": "bounce-report", "checkpoint": rel, "draws": 17})
