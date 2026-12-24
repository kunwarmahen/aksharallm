"""G5c, find then carry forward (pictures/rollout.py): the shape reader, the learned dynamics,
and the glue that turns three readings into a state to draw from."""
import numpy as np
import pytest
import torch

from aksharallm.pictures import rollout as R
from aksharallm.pictures.flow import STATE_SCALE, state_pixels, state_units


def test_the_reader_targets_mark_each_shapes_patch_and_an_absent_slot_marks_nothing():
    reader = R.ShapeReader(d_model=8, grid=8, cell_px=8.0, hidden=16)
    # pixel index 3.5 is the middle of patch 0; 11.6 is in patch 1; 63 is in patch 7
    centres = torch.tensor([[[[3.5, 11.6], [63.0, 0.0], [3.5, 3.5]]]])        # (1, 1, 3, 2)
    present = torch.tensor([[True, True, False]])
    cell, heat = reader.targets(centres, present)
    assert cell[0, 0, :2].tolist() == [0 * 8 + 1, 7 * 8 + 0]
    assert heat[0, 0].sum() == 2 and heat[0, 0, 1] == 1 and heat[0, 0, 56] == 1
    # the absent slot sits in patch 0, where nothing is: it must not mark it
    assert heat[0, 0, 0] == 0
    # ...and an absent slot in a REAL shape's patch must not unmark it
    centres2 = torch.tensor([[[[11.6, 11.6], [11.0, 11.0], [0.0, 0.0]]]])
    _, heat2 = reader.targets(centres2, torch.tensor([[True, False, False]]))
    assert heat2[0, 0, 9] == 1 and heat2[0, 0].sum() == 1


class _Fixed(R.ShapeReader):
    def __init__(self, logits, where):
        super().__init__(d_model=8, grid=8, cell_px=8.0, hidden=16)
        self._l, self._w = logits, where

    def forward(self, hidden):
        return self._l[None], self._w[None]


def test_the_reader_takes_the_strongest_patches_but_never_two_neighbours():
    logits = torch.full((64,), -5.0)
    logits[9], logits[10], logits[27] = 3.0, 2.9, 1.0          # 10 is next to 9; 27 is far
    where = torch.arange(64, dtype=torch.float32)[:, None].repeat(1, 2)
    got = _Fixed(logits, where).read(torch.zeros(1, 64, 8), [2])[0]
    assert got[:, 0].tolist() == [9.0, 27.0]


def test_a_straight_line_fit_through_three_readings_in_any_order():
    p0 = np.array([[10.0, 20.0], [40.0, 30.0]])
    v = np.array([[3.0, -2.0], [-4.0, 1.5]])
    reads = [p0, (p0 + v)[::-1], p0 + 2 * v]                   # the middle frame read in the other order
    last, vel = R.fit_line(reads)
    assert np.allclose(last, p0 + 2 * v) and np.allclose(vel, v)


def test_untrained_dynamics_move_in_a_straight_line_and_treat_shapes_as_a_set():
    torch.manual_seed(0)
    dyn = R.Dynamics(32).eval()
    s = torch.randn(2, 3, 4)
    present = torch.tensor([[True, True, True], [True, True, False]])
    out = dyn(s, present)
    m = present
    assert torch.allclose(out[m][:, :2], (s[..., :2] + s[..., 2:])[m])
    assert torch.allclose(out[..., 2:], s[..., 2:])
    with torch.no_grad():                                        # make the messages matter
        torch.nn.init.normal_(dyn.node[-1].weight, std=0.1)
    out = dyn(s, present)
    perm = [2, 0, 1]
    assert torch.allclose(dyn(s[:, perm], present[:, perm]), out[:, perm], atol=1e-5)
    # an absent shape neither moves nor pushes anyone
    assert torch.equal(out[1, 2], s[1, 2])
    s2 = s.clone()
    s2[1, 2] += 5.0
    assert torch.allclose(dyn(s2, present)[1, :2], out[1, :2], atol=1e-6)


def test_the_dynamics_loss_is_zero_for_straight_motion_and_counts_only_real_shapes():
    dyn = R.Dynamics(16)
    p = torch.tensor([[20.0, 30.0], [40.0, 10.0], [0.0, 0.0]])
    v = torch.tensor([[2.0, 1.0], [-1.0, 3.0], [0.0, 0.0]])
    st = torch.zeros(1, 8, 3, 4)
    for t in range(8):
        st[0, t, :, :2], st[0, t, :, 2:] = p + t * v, v
    st[0, :, 2] = torch.randn(8, 4) * 50                       # junk in the empty slot
    present = torch.tensor([[True, True, False]])
    with torch.no_grad():
        assert float(R.dynamics_loss(dyn, state_units(st), present, 2)) < 1e-10


def test_the_state_handed_to_the_drawing_holds_displacements():
    given = np.array([[[10.0, 10.0]], [[13.0, 11.0]], [[16.0, 12.0]]])     # 3 frames, 1 shape
    rolled = np.array([[[19.0, 13.0]], [[22.0, 14.0]], [[24.0, 16.0]], [[26.0, 18.0]], [[28.0, 20.0]]])
    st = R.state_from(given, rolled, slots=3, frames=8)
    assert st.shape == (8, 3, 4) and np.all(st[:, 1:] == 0)
    assert np.allclose(st[:, 0, :2], np.concatenate([given, rolled])[:, 0])
    assert np.allclose(st[3, 0, 2:], [3.0, 1.0]) and np.allclose(st[5, 0, 2:], [2.0, 2.0])
    assert np.allclose(st[0, 0, 2:], [3.0, 1.0])


def test_a_bounce_report_from_the_rollout_draws_from_exactly_those_numbers(monkeypatch):
    from aksharallm.pictures import bounce as Bo
    from aksharallm.pictures import flow as F
    seen = {}

    def fake_draw(model, caps, **kw):
        seen.update(kw)
        return np.zeros((len(caps), Bo.FRAMES, 64, 64, 3), np.uint8)
    monkeypatch.setattr(F, "draw", fake_draw)
    monkeypatch.setattr(Bo, "context_latents", lambda *a, **k: None)

    class M:
        fc = F.FlowConfig(context_frames=3, state_cond=True)
    pool = Bo.test_set(30, 0, world="collide")
    items = [next(it for it in pool if it["fact"]["count"] == n) for n in (2, 3)]   # one empty slot
    given = np.random.default_rng(0).uniform(10, 50, (2, Bo.FRAMES, 3, 4)).astype(np.float32)
    Bo.draw_from(M(), None, items, state_from="rollout", given_states=given)
    st, present = seen["given_state"]
    assert np.allclose(st.numpy(), given)
    assert present.tolist() == [[k < it["fact"]["count"] for k in range(3)] for it in items]
    with pytest.raises(ValueError, match="given_states"):
        Bo.draw_from(M(), None, items, state_from="rollout")


def test_substeps_still_start_straight_and_report_displacement():
    """With several network steps a frame the shapes carry their own velocity on, but each
    frame reports the displacement it actually made: after a bounce inside a frame the two
    differ, and the drawing's tokens (like the simulator's states) hold the displacement."""
    torch.manual_seed(0)
    dyn = R.Dynamics(32, substeps=5).eval()
    s = torch.randn(2, 3, 4)
    present = torch.ones(2, 3, dtype=torch.bool)
    out = dyn.roll(s, present, 3)
    for t in range(3):
        assert torch.allclose(out[:, t, :, :2], s[..., :2] + (t + 1) * s[..., 2:], atol=1e-5)
        assert torch.allclose(out[:, t, :, 2:], s[..., 2:], atol=1e-5)
    with torch.no_grad():
        torch.nn.init.normal_(dyn.node[-1].weight, std=0.05)
    out = dyn.roll(s, present, 3)
    prev = torch.cat([s[:, None, :, :2], out[:, :-1, :, :2]], 1)
    assert torch.allclose(out[..., 2:], out[..., :2] - prev, atol=1e-6)
    inner = dyn(s, present)
    assert not torch.allclose(inner[..., 2:], out[:, 0, :, 2:])      # its own velocity is not that


def test_numbers_are_made_beside_the_readers_model_and_drawn_by_another(monkeypatch):
    """The reader reads the hidden states of the flow model it was trained beside, so when a
    different model draws (cond-sharp drawing from numbers read over cond), carry_forward must
    run on the reader's model and coder, and the drawing model gets exactly those numbers."""
    from aksharallm.pictures import bounce as Bo
    calls, seen = {}, {}

    def fake_carry(model, coder, reader, dyn, items, true, device):
        calls["model"], calls["coder"] = model, coder
        return [{"reader+learned": np.full((Bo.FRAMES, 3, 4), 7.0, np.float32)} for _ in items]
    monkeypatch.setattr(R, "carry_forward", fake_carry)

    def fake_draw_from(model, tok, items, **kw):
        seen["model"], seen["given"] = model, kw["given_states"]
        z = np.zeros((len(items), Bo.FRAMES, 64, 64, 3), np.uint8)
        return z, z
    monkeypatch.setattr(Bo, "draw_from", fake_draw_from)
    monkeypatch.setattr(Bo, "score", lambda *a, **k: {})
    monkeypatch.setattr(Bo, "render_bounce", lambda *a, **k: np.zeros((Bo.FRAMES, 64, 64, 3), np.uint8))

    class M:
        def __init__(self):
            from aksharallm.pictures.flow import FlowConfig
            self.fc = FlowConfig(context_frames=3, state_cond=True)
    drawer, readers_model = M(), M()
    Bo.report(drawer, "drawer-coder", n_seen=4, n_each=0, world="collide", state_from="rollout",
              rollout=("reader", "dyn", readers_model, "reader-coder"))
    assert calls["model"] is readers_model and calls["coder"] == "reader-coder"
    assert seen["model"] is drawer and np.all(seen["given"] == 7.0)
    Bo.report(drawer, "drawer-coder", n_seen=4, n_each=0, world="collide", state_from="rollout",
              rollout=("reader", "dyn"))
    assert calls["model"] is drawer and calls["coder"] == "drawer-coder"


# ---- where the learned dynamics loses (dynamics-check) ---------------------------------------

from aksharallm.pictures import bounce as B

# two shapes heading straight at each other along a row: they meet in frame 5, after the
# three given frames, and touch no wall before or after
HEAD_ON = (np.array([[32.0, 10.0], [32.0, 54.0]]), np.array([[0.0, 3.0], [0.0, -3.0]]))


def test_the_simulator_restarted_from_its_own_velocity_continues_the_clip():
    path, vel, events = B.collide_states(*HEAD_ON)
    p2, e2 = B.trajectory(*HEAD_ON, collide=True)
    assert np.array_equal(path, p2) and events == e2            # the refactor changed nothing
    te = min(t for t, _, w in events if w.startswith("shape"))
    assert te == 5
    again, _, _ = B.collide_states(path[te], vel[te], frames=B.FRAMES - te)
    assert np.allclose(again, path[te:])
    # the frame's displacement is NOT the velocity after a bounce inside it
    assert not np.allclose(path[te] - path[te - 1], vel[te])


class _Oracle(R.Dynamics):
    """The exact simulator, one frame per call: every arm must then be perfect."""

    def forward(self, s, present):
        px = state_pixels(s.detach().cpu()).numpy().astype(float)
        out = px.copy()
        for b in range(len(px)):
            m = present[b].cpu().numpy()
            p, v, _ = B.collide_states(px[b, m, :2], px[b, m, 2:], frames=2)
            out[b, m, :2], out[b, m, 2:] = p[1], v[1]
        return state_units(torch.from_numpy(out).float())


def test_with_the_exact_physics_as_the_dynamics_nothing_is_lost_and_the_turn_is_whole():
    r = R.breakdown_clip(_Oracle(8), *HEAD_ON, given=3, slots=3)
    assert r["kind"] == "colliding" and r["event_frame"] == 5
    for a in R.ARMS:
        assert r["arms"][a]["ok"] and r["arms"][a]["worst"] < 1e-4
    for sh in r["event"]:
        assert abs(sh["along"]) < 1e-4 and abs(sh["across"]) < 1e-4 and abs(sh["speed"]) < 1e-4
        assert abs(sh["turned"][0] - 1.0) < 1e-4
    assert R._turn_class(r["event"][0]["turned"]) == "in the event's frame"


def test_a_dynamics_that_ignores_collisions_is_blamed_for_the_collision_not_the_approach():
    torch.manual_seed(0)
    straight = R.Dynamics(16).eval()                            # zero last layer: straight lines
    r = R.breakdown_clip(straight, *HEAD_ON, given=3, slots=3)
    arms = r["arms"]
    assert not arms["learned"]["ok"]
    assert arms["learned, then exact"]["ok"]                    # the approach was perfect...
    assert not arms["exact, then learned"]["ok"]                # ...the collision was not
    assert r["approach_px"] < 1e-4
    for sh in r["event"]:
        assert abs(sh["turned"][0]) < 1e-4 and abs(sh["along"]) > 5.0 and abs(sh["across"]) < 1e-4
    assert R._turn_class(r["event"][0]["turned"]) == "not within two frames"


def test_the_first_event_pairs_collisions_and_keeps_walls_single():
    ev = [(3, 0, "left"), (4, 1, "shape"), (4, 2, "shape"), (4, 0, "top"), (6, 0, "shape"), (6, 1, "shape")]
    assert R.first_event(ev, 3, "shape") == (4, [(1, 2)])
    assert R.first_event(ev, 5, "shape") == (6, [(0, 1)])
    assert R.first_event(ev, 3, "wall") == (3, [(0, "left")])
    assert R.first_event(ev, 7, "wall") == (None, [])
    # two collisions in one frame stay two pairs (the simulator appends each as two entries)
    two = [(5, 0, "shape"), (5, 1, "shape"), (5, 1, "shape"), (5, 2, "shape")]
    assert R.first_event(two, 3, "shape") == (5, [(0, 1), (1, 2)])


def test_the_portal_lists_dynamics_checks_and_starts_one_only_for_a_real_rollout(tmp_path, monkeypatch):
    import json

    from aksharallm.portal.jobs import JobError
    from aksharallm.portal.pictures import Pictures
    out = tmp_path / "logs/pictures"
    out.mkdir(parents=True)
    (out / "dynamics-r.json").write_text(json.dumps({"run": "r", "substeps": 10, "tol": 2.0,
                                                     "rows": {"colliding": {"n": 3, "learned": 0.5}}}))
    (out / "dynamics-broken.json").write_text("{")                      # skipped, not fatal
    run = tmp_path / "checkpoints/r"
    run.mkdir(parents=True)
    (run / "rollout.pt").write_bytes(b"")
    p = Pictures(tmp_path)
    got = p.dynamics_checks()
    assert [d["run"] for d in got] == ["r"] and got[0]["rows"]["colliding"]["learned"] == 0.5
    seen = []
    monkeypatch.setattr(p.jobs, "start", lambda argv, label: seen.append(argv) or {})
    p.start({"kind": "dynamics-check", "rollout": "r"})
    assert seen[-1] == ["dynamics-check", "r", "--device", "cpu"]
    with pytest.raises(JobError, match="no rollout run"):
        p.start({"kind": "dynamics-check", "rollout": "nope"})


# ---- a dynamics that waits for contact (dynamics_kind: contact) -------------------------------

def _random_contact(seed=0, wall=False):
    torch.manual_seed(seed)
    dyn = R.ContactDynamics(16, substeps=1).eval()
    for net in (dyn.pair,) + ((dyn.wall,) if wall else ()):
        torch.nn.init.normal_(net[-1].weight, std=0.5)
        torch.nn.init.normal_(net[-1].bias, std=0.5)
    return dyn


def _px(rows):
    return state_units(torch.tensor([rows], dtype=torch.float32))


def test_untrained_contact_dynamics_move_in_a_straight_line():
    dyn = R.ContactDynamics(16).eval()
    s = _px([[30, 20, 0, 3], [32, 40, 0, -3], [10, 10, 2, 2]])
    out = dyn(s, torch.tensor([[True, True, True]]))
    assert torch.allclose(out[..., :2], s[..., :2] + s[..., 2:], atol=1e-6)


def test_two_shapes_in_contact_exchange_along_the_line_and_keep_their_momentum():
    dyn = _random_contact()
    s = _px([[30, 24, 1.0, 3.0], [34, 40, -0.5, -2.0]])           # 16.5 px apart: inside the gate
    present = torch.tensor([[True, True]])
    dv = dyn(s, present)[0, :, 2:] - s[0, :, 2:]
    assert dv.abs().max() > 1e-3                                    # it does act
    assert torch.allclose(dv.sum(0), torch.zeros(2), atol=1e-6)     # equal and opposite
    u = (s[0, 0, :2] - s[0, 1, :2]) / (s[0, 0, :2] - s[0, 1, :2]).norm()
    across = torch.stack([-u[1], u[0]])
    assert torch.allclose(dv @ across, torch.zeros(2), atol=1e-6)   # nothing across the line


def test_shapes_far_apart_do_not_touch_each_other():
    dyn = _random_contact()
    s = _px([[10, 10, 3.0, 3.0], [54, 54, -3.0, -3.0]])            # 62 px apart
    out = dyn(s, torch.tensor([[True, True]]))
    assert torch.allclose(out[..., 2:], s[..., 2:], atol=1e-6)


def test_contact_dynamics_treat_shapes_as_a_set_and_an_absent_one_does_nothing():
    dyn = _random_contact(wall=True)
    s = _px([[30, 24, 1.0, 3.0], [34, 40, -0.5, -2.0], [20, 30, 2.0, 0.0]])
    pr = torch.tensor([[True, True, True]])
    perm = [2, 0, 1]
    assert torch.allclose(dyn(s, pr)[0, perm], dyn(s[:, perm], pr)[0], atol=1e-5)
    pr2 = torch.tensor([[True, True, False]])
    assert torch.allclose(dyn(s, pr2)[0, :2], dyn(s[:, :2], pr2[:, :2])[0], atol=1e-6)
    assert torch.equal(dyn(s, pr2)[0, 2], s[0, 2])


def test_a_saved_contact_dynamics_loads_as_one(tmp_path):
    dyn = _random_contact(wall=True)
    dyn.substeps = 3
    reader = R.ShapeReader(d_model=8, grid=8, cell_px=8.0, hidden=16)
    R.save_parts(tmp_path, R.RolloutConfig(dynamics_kind="contact", dynamics_hidden=16), reader,
                 dyn, {"flow": "x"})
    _, back, blob = R.load_parts(tmp_path)
    assert isinstance(back, R.ContactDynamics) and back.substeps == 3 and blob["dynamics_kind"] == "contact"
    s = _px([[30, 24, 1.0, 3.0], [34, 40, -0.5, -2.0]])
    pr = torch.tensor([[True, True]])
    assert torch.equal(back(s, pr), dyn(s, pr))
    with pytest.raises(ValueError, match="dynamics_kind"):
        R.make_dynamics("springs", 16, 1)


def test_the_contact_run_is_k10_with_one_key_changed():
    from aksharallm.config import config_to_dict
    from aksharallm.pictures.train_rollout import load_rollout_config
    a = config_to_dict(load_rollout_config("configs/rollout-collide-k10.yaml"))
    b = config_to_dict(load_rollout_config("configs/rollout-collide-contact.yaml"))
    for d in (a, b):
        d.pop("name"), d.pop("out_dir")
    assert {k for k in a if a[k] != b[k]} == {"dynamics_kind"} and b["dynamics_kind"] == "contact"


# ---- the bounds and guards added after the first contact run diverged (docs/26) ---------------

def test_the_contact_exchange_is_bounded_however_large_the_network_says():
    dyn = _random_contact()
    with torch.no_grad():
        dyn.pair[-1].bias.fill_(1e6)                                # a network gone wild
    s = _px([[30, 24, 1.0, 3.0], [34, 40, -0.5, -2.0]])
    dv = dyn(s, torch.tensor([[True, True]]))[0, :, 2:] - s[0, :, 2:]
    assert torch.isfinite(dv).all()
    assert dv.norm(dim=-1).max() <= R.ContactDynamics.G_MAX + 1e-5


def test_the_contact_gate_cannot_narrow_into_a_step():
    dyn = R.ContactDynamics(16)
    with torch.no_grad():
        dyn.log_w.fill_(-50.0)                                      # width e^-50 if unbounded
    w = R.ContactDynamics.W_MIN_PX / STATE_SCALE
    out = dyn.gate(dyn.r0.detach() + torch.tensor([0.5 * w]))
    assert 0.2 < float(out) < 0.5                                   # sigmoid(-0.5) = 0.38, not 0


def _quad():
    lin = torch.nn.Linear(2, 1)
    return lin, torch.optim.SGD(lin.parameters(), lr=0.1)


def test_a_non_finite_loss_or_gradient_changes_no_weight():
    lin, opt = _quad()
    before = [p.detach().clone() for p in lin.parameters()]
    assert not R.guarded_step(lin.parameters(), opt, lin(torch.ones(1, 2)).sum() * float("nan"))
    inf = lin(torch.ones(1, 2)).sum() + float("inf")                 # infinite loss, finite gradient
    assert not R.guarded_step(lin.parameters(), opt, inf)
    w = lin.weight
    bad = torch.sqrt((w - w.detach()).abs().sum())                  # finite loss, NaN gradient
    assert torch.isfinite(bad) and not R.guarded_step(lin.parameters(), opt, bad)
    assert all(torch.equal(a, b) for a, b in zip(before, lin.parameters()))
    assert R.guarded_step(lin.parameters(), opt, lin(torch.ones(1, 2)).sum())
    assert not all(torch.equal(a, b) for a, b in zip(before, lin.parameters()))


def test_the_best_weights_are_the_lowest_finite_validation_and_come_back():
    lin, _ = _quad()
    best = R.BestWeights()
    with torch.no_grad():
        lin.weight.fill_(1.0)
    assert best.offer(lin, 2.0, 100)
    with torch.no_grad():
        lin.weight.fill_(2.0)
    assert best.offer(lin, 1.5, 200)
    with torch.no_grad():
        lin.weight.fill_(3.0)
    assert not best.offer(lin, 1.8, 300)                            # worse
    assert not best.offer(lin, float("nan"), 400)                   # not a number
    with torch.no_grad():
        lin.weight.fill_(float("nan"))
    assert not best.offer(lin, 0.1, 500)                            # better, but NaN weights
    assert best.restore(lin) and best.step == 200 and torch.all(lin.weight == 2.0)


def test_weights_that_are_not_finite_are_never_saved(tmp_path):
    dyn = _random_contact()
    with torch.no_grad():
        dyn.pair[-1].bias.fill_(float("nan"))
    reader = R.ShapeReader(d_model=8, grid=8, cell_px=8.0, hidden=16)
    with pytest.raises(ValueError, match="not finite"):
        R.save_parts(tmp_path, R.RolloutConfig(dynamics_kind="contact", dynamics_hidden=16),
                     reader, dyn, {"flow": "x"})
    assert not (tmp_path / "rollout.pt").exists()


# ---- the sharper reader: the given frames' pixels (docs/26 § A sharper reader) ----------------

def test_the_pixel_reader_marks_the_nearest_pixel_and_an_absent_slot_marks_nothing():
    reader = R.PixelReader(width=8, blocks=1)
    centres = torch.tensor([[[10.6, 20.4], [5.49, 63.0], [0.0, 0.0]]])
    cell, heat = reader.targets(centres, torch.tensor([[True, True, False]]))
    assert cell[0, :2].tolist() == [11 * 64 + 20, 5 * 64 + 63]
    assert heat[0].sum() == 2 and heat[0, 0] == 0


def test_the_pixel_readers_offset_is_taught_at_every_pixel_near_a_centre():
    """Whichever of the pixels around a centre wins the heat map, its offset must have been
    taught, so the position loss reads all of them: one wrong neighbour must cost."""
    reader = R.PixelReader(width=8, blocks=1)
    centres = torch.tensor([[[10.2, 20.0]]])
    pres = torch.tensor([[True]])
    good = centres[0, 0].expand(64 * 64, 2).clone()

    def loss_with(where):
        reader.forward = lambda x: (torch.zeros(1, 64 * 64), where[None])
        return reader.loss(torch.zeros(1, 1, 64, 64), centres, pres)[2]
    assert loss_with(good) == 0
    bad = good.clone()
    bad[11 * 64 + 20] += 1.0                         # a neighbour, not the nearest pixel (10, 20)
    assert loss_with(bad) > 0


def test_the_pixel_reader_takes_the_strongest_pixels_but_none_close_to_one_taken():
    reader = R.PixelReader(width=8, blocks=1)
    logits = torch.full((64 * 64,), -5.0)
    a, b, c = 10 * 64 + 10, 10 * 64 + 13, 40 * 64 + 40     # b is 3 px from a: the same shape
    logits[a], logits[b], logits[c] = 3.0, 2.9, 1.0
    where = reader.mids.clone()
    reader.forward = lambda x: (logits[None], where[None])
    got = reader.read(torch.zeros(1, 1, 64, 64), [2])[0]
    assert got.tolist() == [[10.0, 10.0], [40.0, 40.0]]


def test_the_pixel_reader_is_blind_to_colour():
    """Purple triangles are held out: a reader that saw colour could learn they never occur."""
    from aksharallm.pictures import bounce as Bo
    item = Bo.test_set(n_seen=1, n_each=0, world="collide")[0]
    f = dict(item["fact"])
    red, blue = (Bo.render_bounce({**f, "colour": col}, item["seed"])[:3] for col in ("red", "blue"))
    assert not np.array_equal(red, blue)
    assert torch.equal(R.frame_input(red), R.frame_input(blue))
    assert R.frame_input(red).shape == (3, 1, 64, 64) and R.frame_input(red).sum() > 0


def test_a_saved_pixel_reader_loads_as_one(tmp_path):
    reader = R.PixelReader(width=8, blocks=2)
    dyn = R.make_dynamics("pairs", 16, 1)
    R.save_parts(tmp_path, R.RolloutConfig(), reader, dyn, {"flow": "x"})
    back, _, blob = R.load_parts(tmp_path)
    assert isinstance(back, R.PixelReader) and blob["reader_shape"]["kind"] == "pixels"
    x = torch.rand(2, 1, 64, 64)
    assert torch.equal(back(x)[0], reader.eval()(x)[0])


def test_carry_forward_reads_a_pixel_reader_off_the_given_frames(monkeypatch):
    """A pixel reader reads the true given frames, and the flow model's states are never asked
    for; the centres it returns are what the given frames hold."""
    from aksharallm.pictures import bounce as Bo
    from aksharallm.pictures.flow import FlowConfig
    monkeypatch.setattr(R, "given_hidden", lambda *a, **k: (_ for _ in ()).throw(AssertionError("asked")))

    class Blobs(R.PixelReader):
        def read(self, x, counts):                   # blob centres of the mask it is handed
            from aksharallm.pictures.reader import blobs
            out = []
            for m, n in zip(x[:, 0].numpy().astype(bool), counts):
                out.append(np.stack([b.mean(0) for b in blobs(m)])[:n])
            return out

    class M:
        fc = FlowConfig(context_frames=3, state_cond=True)
    items = Bo.test_set(n_seen=3, n_each=0, world="collide")
    true = np.stack([Bo.render_bounce(it["fact"], it["seed"]) for it in items])
    res = R.carry_forward(M(), None, Blobs(width=8, blocks=1), R.make_dynamics("pairs", 16, 1),
                          items, true, "cpu")
    for it, r in zip(items, res):
        st, _ = Bo.clip_state(it["fact"], it["seed"])
        n = it["fact"]["count"]
        off = Bo.centroid_offset(it["fact"]["shape"])
        for t in range(3):
            assert Bo.position_error(r["given"][t] - off, st[t, :n, :2]) < 0.6


def test_the_sharp_run_is_k10_with_a_pixel_reader_and_k10s_own_dynamics():
    from aksharallm.config import config_to_dict
    from aksharallm.pictures.train_rollout import load_rollout_config
    a = config_to_dict(load_rollout_config("configs/rollout-collide-k10.yaml"))
    b = config_to_dict(load_rollout_config("configs/rollout-collide-sharp.yaml"))
    for d in (a, b):
        d.pop("name"), d.pop("out_dir")
    assert {k for k in a if a[k] != b[k]} == {"reader_kind", "reader_from", "reader_steps", "dynamics_from"}
    assert b["reader_kind"] == "pixels" and b["reader_from"] is None
    assert b["dynamics_from"] == "checkpoints/rollout-collide-k10/rollout.pt"


# ---- weighting the dynamics loss toward collisions ------------------------------------------

def test_contact_frames_mark_the_frames_around_a_collision_and_not_a_wall():
    from aksharallm.pictures.bounce import contact_frames
    c = contact_frames([(4, 0, "shape"), (4, 1, "shape"), (2, 2, "top"), (7, 1, "shape-v")],
                       slots=3, frames=8)
    assert c[:, 0].nonzero()[0].tolist() == [3, 4, 5]
    assert c[:, 1].nonzero()[0].tolist() == [3, 4, 5, 6, 7]
    assert not c[:, 2].any()


def test_all_ones_weights_give_exactly_the_plain_dynamics_loss():
    import torch
    from aksharallm.pictures.rollout import Dynamics, dynamics_loss
    torch.manual_seed(0)
    dyn = Dynamics(32)
    for q in dyn.parameters():
        torch.nn.init.normal_(q, std=0.1)
    st = torch.randn(4, 8, 3, 4)
    pres = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 1]], dtype=torch.bool)
    plain = dynamics_loss(dyn, st, pres, 2)
    ones = dynamics_loss(dyn, st, pres, 2, weight=torch.ones(4, 5, 3))
    assert torch.allclose(plain, ones, rtol=0, atol=1e-7)
    # the plain loss is the mean squared error over present shapes, frames and the 4 numbers
    pred = dyn.roll(st[:, 2], pres, 5)
    m = pres[:, None, :, None].float()
    want = (((pred - st[:, 3:]) ** 2) * m).sum() / (m.sum() * 4 * 5)
    assert torch.allclose(plain, want, rtol=0, atol=1e-7)


def test_a_weighted_entry_counts_more_in_the_dynamics_loss():
    import torch
    from aksharallm.pictures.rollout import Dynamics, dynamics_loss
    dyn = Dynamics(32)                       # zero-init: carries every shape straight on
    st = torch.zeros(1, 8, 2, 4)
    st[0, 3:, 0, 0] = 1.0                    # shape 0 is off in every predicted frame
    pres = torch.ones(1, 2, dtype=torch.bool)
    w = torch.ones(1, 5, 2)
    w[:, :, 0] = 4.0                         # ...and its frames are the weighted ones
    plain = float(dynamics_loss(dyn, st, pres, 2))
    heavy = float(dynamics_loss(dyn, st, pres, 2, weight=w))
    assert abs(plain - 1 / 8) < 1e-6         # error 1 on 1 of 8 numbers per frame
    assert abs(heavy - 4 / 20) < 1e-6        # weight 4 of a total 4*4 + 4*1 per frame
    w2 = torch.ones(1, 5, 2)
    w2[:, :, 1] = 4.0                        # weighting the shape that is right lowers it
    assert float(dynamics_loss(dyn, st, pres, 2, weight=w2)) < plain


def test_the_contact_weighted_run_is_k10_with_a_weighted_loss_and_the_pixel_reader():
    from aksharallm.config import config_to_dict
    from aksharallm.pictures.train_rollout import load_rollout_config
    a = config_to_dict(load_rollout_config("configs/rollout-collide-k10.yaml"))
    b = config_to_dict(load_rollout_config("configs/rollout-collide-contactw.yaml"))
    for d in (a, b):
        d.pop("name"), d.pop("out_dir")
    assert {k for k in a if a[k] != b[k]} == {"contact_weight", "reader_kind", "reader_from"}
    assert a["contact_weight"] == 0 and b["contact_weight"] > 0
    assert b["reader_from"] == "checkpoints/rollout-collide-sharp/rollout.pt"
    assert b["reader_kind"] == "pixels" and b["dynamics_from"] is None


def test_a_borrowed_reader_must_be_the_kind_the_config_names(tmp_path):
    from aksharallm.pictures.train_rollout import borrow_reader
    R.save_parts(tmp_path, R.RolloutConfig(reader_kind="pixels"), R.PixelReader(8, 2),
                 R.Dynamics(16), {"flow": "x.pt"})
    path = str(tmp_path / "rollout.pt")
    got = borrow_reader(R.RolloutConfig(flow="x.pt", reader_from=path, reader_kind="pixels"), "cpu")
    assert got.kind == "pixels"
    with pytest.raises(SystemExit, match="reader_kind"):
        borrow_reader(R.RolloutConfig(flow="x.pt", reader_from=path, reader_kind="hidden"), "cpu")
    with pytest.raises(SystemExit, match="not y.pt"):
        borrow_reader(R.RolloutConfig(flow="y.pt", reader_from=path, reader_kind="pixels"), "cpu")


def test_the_seed_rerun_is_k10_with_only_the_seed_and_the_borrowed_pixel_reader_changed():
    from aksharallm.config import config_to_dict
    from aksharallm.pictures.train_rollout import load_rollout_config
    a = config_to_dict(load_rollout_config("configs/rollout-collide-k10.yaml"))
    b = config_to_dict(load_rollout_config("configs/rollout-collide-k10-seed2.yaml"))
    for d in (a, b):
        d.pop("name"), d.pop("out_dir")
    assert {k for k in a if a[k] != b[k]} == {"seed", "reader_kind", "reader_from"}
    assert b["reader_from"] == "checkpoints/rollout-collide-sharp/rollout.pt"
    assert b["reader_kind"] == "pixels" and b["contact_weight"] == 0


@pytest.mark.parametrize("base, run", [
    ("rollout-collide-k10-seed2", "rollout-collide-k10-seed3"),
    ("rollout-collide-k10-seed2", "rollout-collide-k10-seed4"),
    ("rollout-collide-contactw", "rollout-collide-contactw-seed2"),
    ("rollout-collide-contactw", "rollout-collide-contactw-seed3"),
])
def test_each_extra_seed_changes_only_the_seed(base, run):
    from aksharallm.config import config_to_dict
    from aksharallm.pictures.train_rollout import load_rollout_config
    a = config_to_dict(load_rollout_config(f"configs/{base}.yaml"))
    b = config_to_dict(load_rollout_config(f"configs/{run}.yaml"))
    assert b["name"] == run and b["out_dir"] == f"checkpoints/{run}"
    for d in (a, b):
        d.pop("name"), d.pop("out_dir")
    assert {k for k in a if a[k] != b[k]} == {"seed"}
