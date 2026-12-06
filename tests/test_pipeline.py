"""Tests are written against what a buyer of the labels relies on, not against internals:
boundaries land on measured events, bad model output never reaches the dataset unflagged,
unusable footage is never labelled, and a re-run costs nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2

import numpy as np
import pandas as pd
import pytest
from conftest import CYCLES, DARK, ScriptedHands, right_hand_at, scripted_vlm

from egoannot import annotate
from egoannot.config import Config
from egoannot.events import Chunk, activity_chunks, detect_events, hand_signals, suppress
from egoannot.export import export_dataset
from egoannot.hands import PrecomputedBackend, build_tracks, merge_views, resolve_sides, view_boxes
from egoannot.metrics import evaluate, segment_f1, tiou
from egoannot.pipeline import annotate_clip
from egoannot.schema import HandAction, Segment, Slots
from egoannot.verify import verify_segment
from egoannot.video import probe
from egoannot.vlm import MockClient, VLMRunner, strict_schema


def scripted_tracks(cfg: Config, fps: float = 10.0, duration: float = 12.0):
    t = np.arange(0, duration, 1 / fps)
    per_frame = [ScriptedHands().process(x, None) for x in t]
    return build_tracks(t, per_frame, cfg.hands)


def mock_cfg(tmp_path) -> Config:
    cfg = Config()
    cfg.vlm.provider, cfg.vlm.bulk_model, cfg.vlm.strong_model = "mock", "mock", "mock"
    cfg.vlm.cache_dir = str(tmp_path / "vlm_cache")
    cfg.verify.ground_hands = True  # off by default; these tests exercise the mechanism
    return cfg


# ---------- L3: events ----------

def test_events_find_scripted_grasps_and_releases():
    cfg = Config()
    tracks = scripted_tracks(cfg)
    sig = hand_signals(tracks, None, 640 / 360, cfg.events)
    events = detect_events(tracks, sig, cfg.events)
    for enter, grasp, release, exit_ in CYCLES:
        for kind, when in (("hand_enter", enter), ("grasp", grasp), ("release", release), ("hand_exit", exit_)):
            hits = [e for e in events if e.kind == kind and e.hand == "right" and abs(e.t_s - when) <= 0.2]
            assert hits, f"no {kind} event within 0.2s of {when}s"
    assert not [e for e in events if e.hand == "left"], "left hand never appears, so it must produce no events"


def test_candidates_are_numbered_in_time_order_and_separated():
    cfg = Config()
    tracks = scripted_tracks(cfg)
    cands = suppress(detect_events(tracks, hand_signals(tracks, None, 640 / 360, cfg.events), cfg.events), cfg.events.nms_s)
    times = [c.t_s for c in cands]
    assert times == sorted(times)
    assert [c.id for c in cands] == [f"B{i + 1}" for i in range(len(cands))]
    assert all(b - a >= cfg.events.nms_s - 1e-9 for a, b in zip(times, times[1:]))


def test_chunks_exclude_unusable_footage_and_split_long_stretches_at_events():
    cfg = Config()
    cfg.segment.max_chunk_s = 3.0
    tracks = scripted_tracks(cfg)
    cands = suppress(detect_events(tracks, hand_signals(tracks, None, 640 / 360, cfg.events), cfg.events), cfg.events.nms_s)
    bad = (tracks.t >= 2.0) & (tracks.t < 2.5)
    chunks = activity_chunks(tracks, bad, cands, cfg.segment)
    for ch in chunks:
        assert ch.end_s - ch.start_s <= cfg.segment.max_chunk_s + 1e-6
        assert not (ch.start_s < 2.5 and ch.end_s > 2.0), "a chunk overlaps unusable footage"
    cand_times = {round(c.t_s, 3) for c in cands}
    interior_cuts = [ch.start_s for ch in chunks if ch.hard_start is False and ch.start_s not in (1.0, 2.5, 8.5)]
    assert all(round(c, 3) in cand_times for c in interior_cuts), "a length cut was not placed on a measured event"


# ---------- L2: hands ----------

def test_two_hands_with_same_label_are_resolved_by_image_position():
    left_kp, right_kp = np.full((21, 2), 0.2), np.full((21, 2), 0.8)
    dets = resolve_sides([{"side": "right", "conf": 0.9, "kp": right_kp, "kp3d": None},
                          {"side": "right", "conf": 0.8, "kp": left_kp, "kp3d": None}])
    assert {d["side"]: float(d["kp"][0, 0]) for d in dets} == {"left": 0.2, "right": 0.8}


def test_short_gaps_are_filled_and_flagged_and_flicker_is_dropped():
    cfg = Config()
    t = np.arange(0, 3, 0.1)
    kp = right_hand_at(2.0)
    per_frame = [[{"side": "right", "conf": 0.9, "kp": kp, "kp3d": None}] if 0.5 <= x < 2.0 else [] for x in t]
    per_frame[10] = []                                                          # one-frame miss inside a track
    per_frame[27] = [{"side": "left", "conf": 0.9, "kp": kp, "kp3d": None}]     # one-frame flicker
    tracks = build_tracks(t, per_frame, cfg.hands)
    assert tracks.visible("right")[10] and tracks.interp["right"][10]
    assert tracks.interp["right"].sum() == 1
    assert not tracks.visible("left").any()


def test_precomputed_backend_reads_vendor_layout(tmp_path, video):
    cfg = Config()
    meta = probe(video, cfg.analysis_fps)
    kp_px = (right_hand_at(3.0) * np.array([meta.width, meta.height])).tolist()
    rows = [{"clip_id": meta.clip_id, "frame": 90, "t_s": 3.0,
             "right": {"confidence": 0.9, "keypoints_2d": kp_px}, "left": {"confidence": 0.0, "keypoints_2d": None}},
            {"clip_id": "another_clip", "t_s": 3.0, "right": {"confidence": 0.9, "keypoints_2d": kp_px}}]
    path = tmp_path / "hands.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cfg.hands.precomputed_path = str(path)
    dets = PrecomputedBackend(cfg.hands, meta).process(3.0, None)
    assert [d["side"] for d in dets] == ["right"]
    assert np.allclose(dets[0]["kp"], right_hand_at(3.0), atol=1e-6), "pixel keypoints were not normalised"
    assert PrecomputedBackend(cfg.hands, meta).process(5.0, None) == []


# ---------- L4: the model's output is constrained and validated ----------

def _chunk_with_candidates(cfg):
    tracks = scripted_tracks(cfg)
    cands = suppress(detect_events(tracks, hand_signals(tracks, None, 640 / 360, cfg.events), cfg.events), cfg.events.nms_s)
    chunk = Chunk(1.0, 6.0, [c for c in cands if 1.0 < c.t_s < 6.0])
    return tracks, chunk


def _seg(start, end, **kw):
    base = {"start": start, "end": end, "instruction": "move the block to the tray", "verb": "move", "object": "block",
            "tool": "", "target": "tray", "state_change": "", "left_verb": "absent", "left_object": "",
            "right_verb": "move", "right_object": "block", "confidence": 0.9}
    return {**base, **kw}


def test_invalid_model_output_is_rejected_or_repaired(tmp_path, video):
    cfg = mock_cfg(tmp_path)
    meta = probe(video, cfg.analysis_fps)
    tracks, chunk = _chunk_with_candidates(cfg)
    grasp = next(c for c in chunk.candidates if c.kind == "grasp")
    release = next(c for c in chunk.candidates if c.kind == "release")

    def messy(prompt, schema):
        return {"segments": [
            _seg(grasp.id, release.id),                                # valid
            _seg("B999", "E", instruction="hallucinated boundary"),     # unknown id -> dropped
            _seg(release.id, grasp.id, instruction="reversed"),         # end before start -> dropped
            _seg(f"T:{grasp.t_s + 0.3:.2f}", "E", instruction="put the block down", right_verb="Place"),  # overlaps
            _seg("T:99", "E", instruction="outside the stretch"),       # out of range -> dropped
        ]}

    segs, notes = annotate.segment_chunk(VLMRunner(MockClient(messy), cfg.vlm), meta, chunk, tracks, "", cfg, "c00s")
    assert [s.instruction for s in segs] == ["move the block to the tray", "put the block down"]
    assert (segs[0].start_s, segs[0].end_s) == (round(grasp.t_s, 3), round(release.t_s, 3))
    assert segs[1].start_s == segs[0].end_s, "overlap was not trimmed to the previous step's end"
    assert segs[1].hand_actions[1].verb == "place", "hand verb was not normalised to the taxonomy"
    assert sum("dropped" in n for n in notes) == 3 and any("trimmed overlap" in n for n in notes)


def test_free_timestamp_next_to_a_measured_event_snaps_to_it(tmp_path, video):
    cfg = mock_cfg(tmp_path)
    meta = probe(video, cfg.analysis_fps)
    tracks, chunk = _chunk_with_candidates(cfg)
    grasp = next(c for c in chunk.candidates if c.kind == "grasp")

    release = next(c for c in chunk.candidates if c.kind == "release")
    chunk = Chunk(chunk.start_s, chunk.end_s, [grasp, release])  # two events, 2 s apart
    mid = (grasp.t_s + release.t_s) / 2

    def near(prompt, schema):
        return {"segments": [_seg(f"T:{grasp.t_s + 0.3:.2f}", "E")]}

    def far(prompt, schema):
        return {"segments": [_seg(f"T:{mid:.2f}", "E")]}

    segs, _ = annotate.segment_chunk(VLMRunner(MockClient(near), cfg.vlm), meta, chunk, tracks, "", cfg, "x")
    assert segs[0].start_s == round(grasp.t_s, 3) and segs[0].boundary_source == "kinematic"
    segs, _ = annotate.segment_chunk(VLMRunner(MockClient(far), cfg.vlm), meta, chunk, tracks, "", cfg, "x")
    assert segs[0].start_s == round(mid, 2) and segs[0].boundary_source == "vlm_free"
    assert _verify(segs[0])["boundary_measured"] == "warn"


def test_failed_model_call_falls_back_to_unlabelled_segments_flagged_for_review(tmp_path, video):
    cfg = mock_cfg(tmp_path)
    meta = probe(video, cfg.analysis_fps)
    tracks, chunk = _chunk_with_candidates(cfg)
    segs, notes = annotate.segment_chunk(VLMRunner(MockClient(None), cfg.vlm), meta, chunk, tracks, "", cfg, "x")
    assert segs and all(s.boundary_source == "fallback" and not s.instruction for s in segs)
    assert segs[0].start_s == chunk.start_s and segs[-1].end_s == chunk.end_s
    assert any("VLM call failed" in n for n in notes)


def test_strict_schema_closes_every_object_and_inlines_refs():
    def walk(node):
        if isinstance(node, dict):
            assert "$ref" not in node
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(strict_schema(annotate.ChunkOut))


# ---------- L7: verification ----------

def _verify(seg, cfg=None, unusable=()):
    cfg = cfg or Config()
    tracks = scripted_tracks(cfg)
    sig = hand_signals(tracks, None, 640 / 360, cfg.events)
    events = detect_events(tracks, sig, cfg.events)
    verify_segment(seg, tracks, sig, events, list(unusable), cfg)
    return {c.name: c.status for c in seg.checks}


def _labelled(start, end, left="absent", right="move", verb="move", conf=0.9, instruction="move the block to the tray"):
    return Segment(segment_id="s", start_s=start, end_s=end, instruction=instruction,
                   slots=Slots(verb=verb, object="block", target="tray"), model_confidence=conf,
                   hand_actions=[HandAction(side="left", verb=left), HandAction(side="right", verb=right)])


def test_consistent_label_is_auto_accepted():
    seg = _labelled(3.0, 5.0)
    checks = _verify(seg)
    assert set(checks.values()) == {"pass"}, checks
    assert seg.needs_review is False and seg.confidence == pytest.approx(0.9)


def test_label_naming_a_hand_that_is_not_in_view_is_sent_to_review():
    seg = _labelled(3.0, 5.0, left="grasp", right="absent", verb="grasp")
    checks = _verify(seg)
    assert checks["hand_presence"] == "fail"
    assert seg.needs_review is True and seg.confidence < 0.3


def test_pickup_label_without_a_measured_grasp_is_flagged():
    seg = _labelled(3.9, 4.3, right="grasp", verb="pick up")  # mid-carry: no hand closes within 0.75 s of this
    assert _verify(seg)["grasp_evidence"] == "warn"
    assert _verify(_labelled(2.5, 3.5, right="grasp", verb="pick up"))["grasp_evidence"] == "pass"


def test_segment_over_unusable_footage_and_unlabelled_segment_fail():
    from egoannot.schema import UnusableSpan
    seg = _labelled(3.0, 5.0)
    assert _verify(seg, unusable=[UnusableSpan(start_s=3.5, end_s=4.5, reason="dark")])["usable_footage"] == "fail"
    assert seg.needs_review
    blank = Segment(segment_id="s", start_s=3.0, end_s=5.0)
    assert _verify(blank)["label_form"] == "fail" and blank.needs_review and blank.confidence == 0


def test_person_description_and_low_model_confidence_lower_confidence():
    seg = _labelled(3.0, 5.0, instruction="The worker moves the block", conf=0.45)
    checks = _verify(seg)
    assert checks["label_form"] == "warn" and checks["model_confidence"] == "warn"
    assert seg.needs_review


# ---------- metrics ----------

def test_metrics_follow_the_wgo_protocol():
    assert tiou((0, 4), (1, 4)) == pytest.approx(0.75)
    r = segment_f1([(0, 4), (4, 6), (10, 11)], [(1, 4), (4, 6.2), (7, 9)], 0.75)
    assert (r["tp"], r["pred"], r["gold"]) == (2, 3, 3) and r["f1"] == pytest.approx(2 / 3, abs=1e-4)
    assert segment_f1([(0, 10), (0, 10)], [(0, 10)], 0.75)["tp"] == 1, "one gold segment must not be matched twice"
    out = evaluate({"a": [{"start_s": 0, "end_s": 1.5}]}, {"a": [{"start_s": 0, "end_s": 1.5}], "b": [{"start_s": 0, "end_s": 5}]})
    assert out["segment"]["recall"] == 0.5 and out["short_segment_recall(<2s)"] == 1.0


# ---------- end to end ----------

def test_end_to_end_on_synthetic_clip(tmp_path, video):
    cfg = mock_cfg(tmp_path)
    out = tmp_path / "out"
    client = MockClient(scripted_vlm)
    ann = annotate_clip(video, cfg, out, client=client, hand_backend=ScriptedHands())

    # L0: the dark stretch is found, and nothing is labelled inside it
    dark = [u for u in ann.unusable if u.reason == "dark"]
    assert len(dark) == 1 and abs(dark[0].start_s - DARK[0]) < 0.3 and abs(dark[0].end_s - DARK[1]) < 0.3
    assert all(s.end_s <= dark[0].start_s or s.start_s >= dark[0].end_s for s in ann.segments)

    # L4: one step per scripted pick-and-place, with boundaries on the measured grasp and release
    assert len(ann.segments) == len(CYCLES)
    for seg, (_, grasp, release, _) in zip(ann.segments, CYCLES):
        assert abs(seg.start_s - grasp) <= 0.2 and abs(seg.end_s - release) <= 0.2
        assert seg.boundary_source == "kinematic"
        # frame snap: both boundaries re-measured at the video's frame rate, within one frame of the script
        assert seg.start_snap == "frame" and seg.end_snap == "frame"
        assert abs(seg.start_s - grasp) <= 1.01 / 30 and abs(seg.end_s - release) <= 1.01 / 30
        assert seg.start_frame == round(seg.start_s * 30) and seg.end_frame == round(seg.end_s * 30)
        assert seg.needs_review is False, [c for c in seg.checks if c.status != "pass"]
    assert ann.scene.task == "move blocks to the tray"
    assert ann.stats["auto_accepted"] == 2 and ann.stats["kinematic_boundary_frac"] == 1.0

    # scored against the script as gold, with the published protocol
    gold = {ann.meta.clip_id: [{"start_s": g, "end_s": r} for _, g, r, _ in CYCLES]}
    score = evaluate({ann.meta.clip_id: [s.model_dump() for s in ann.segments]}, gold)
    assert score["segment"]["f1"] == 1.0

    # export: tables exist, are readable, and the review queue is empty for a clean clip
    summary = export_dataset(out)
    dest = out / "annotations"
    actions = pd.read_parquet(dest / "actions.parquet")
    hands = pd.read_parquet(dest / "hands.parquet")
    assert list(actions["instruction"]) == ["move the block to the tray"] * 2
    assert {"slot_target", "right_verb", "confidence", "needs_review", "boundary_source"} <= set(actions.columns)
    assert len(pd.read_parquet(dest / "unusable.parquet")) == len(ann.unusable)
    assert hands["right_keypoints_2d"].notna().sum() > 50 and hands["left_keypoints_2d"].notna().sum() == 0
    assert (dest / "review_queue.jsonl").read_text(encoding="utf-8") == ""
    assert summary["clips"] == 1 and summary["auto_accept_rate"] == 1.0

    # re-run without a hand backend: perception must come from the cache, with identical results
    again = annotate_clip(video, cfg, out, client=MockClient(scripted_vlm))
    assert [(s.start_s, s.end_s) for s in again.segments] == [(s.start_s, s.end_s) for s in ann.segments]
    assert again.hand_backend == "scripted"


def test_end_to_end_wrong_hand_is_escalated_then_auto_accepted(tmp_path, video):
    """Bulk model blames the wrong hand; the check catches it; the strong model fixes it."""
    cfg = mock_cfg(tmp_path)
    cfg.vlm.strong_model = "mock-strong"

    def careless(prompt, schema):
        data = scripted_vlm(prompt, schema)
        if schema.__name__ == "ChunkOut":
            for s in data["segments"]:
                s.update(left_verb="move", left_object="block", right_verb="absent", right_object="")
        return data

    client = MockClient(careless)
    ann = annotate_clip(video, cfg, tmp_path / "out", client=client, hand_backend=ScriptedHands())
    assert ann.stats["escalated"] == 2
    assert all(s.escalated and s.labeler_model == "mock-strong" and not s.needs_review for s in ann.segments)
    assert all(h.verb == "move" for s in ann.segments for h in s.hand_actions if h.side == "right")
    relabel_prompts = [p for p in client.calls if "automatic check disagreed" in p]
    assert len(relabel_prompts) == 2 and "right hand: in view 100%" in relabel_prompts[0]


def test_end_to_end_without_any_model_still_produces_measured_layers(tmp_path, video):
    cfg = Config()
    cfg.vlm.provider = "none"
    ann = annotate_clip(video, cfg, tmp_path / "out", hand_backend=ScriptedHands())
    assert ann.cost == [] and ann.stats["usd"] == 0
    assert ann.segments and all(s.needs_review and not s.instruction for s in ann.segments)
    assert len(ann.candidates) >= 8 and ann.unusable


def test_transient_model_failure_is_retried_and_permanent_failure_is_not(tmp_path):
    from egoannot.vlm import VLMResult

    class Flaky:
        provider = "flaky"

        def __init__(self, failures, transient):
            self.failures, self.transient, self.n = failures, transient, 0

        def generate(self, model, system, prompt, images, schema, max_output_tokens):
            self.n += 1
            if self.n <= self.failures:
                return VLMResult(None, error="boom", transient=self.transient)
            return VLMResult(schema.model_validate(scripted_vlm(prompt, schema)), 10, 5)

    cfg = mock_cfg(tmp_path)
    cfg.vlm.retry_backoff_s = 0.0
    recovering, permanent, hopeless = Flaky(2, True), Flaky(1, False), Flaky(99, True)
    assert VLMRunner(recovering, cfg.vlm).call("scene", "m", "", "p", [], annotate.SceneOut).data is not None
    assert recovering.n == 3
    assert VLMRunner(permanent, cfg.vlm).call("scene", "m", "", "p2", [], annotate.SceneOut).data is None
    assert permanent.n == 1, "a non-transient failure must not be retried"
    runner = VLMRunner(hopeless, cfg.vlm)
    assert runner.call("scene", "m", "", "p3", [], annotate.SceneOut).data is None
    assert hopeless.n == cfg.vlm.max_retries + 1 and runner.costs()[0].calls == 3


def test_without_hand_requirement_all_usable_footage_is_chunked():
    cfg = Config()
    cfg.segment.require_hands = False
    tracks = scripted_tracks(cfg)
    bad = (tracks.t >= DARK[0]) & (tracks.t < DARK[1])
    chunks = activity_chunks(tracks, bad, [], cfg.segment)
    assert [(round(c.start_s, 1), round(c.end_s, 1)) for c in chunks] == [(0.0, DARK[0]), (DARK[1], 12.0)]


def test_assetzen_adapter_places_chunk_relative_timestamps_and_drops_unplaceable_frames(tmp_path):
    from egoannot.adapters import assetzen_hands_to_jsonl
    kp = (right_hand_at(3.0) * np.array([1920, 1080])).tolist()
    hand = {"chirality": "right", "landmark_confidences": [0.9] * 21, "landmarks_2d": kp, "landmarks_3d": [[0, 0, 0]] * 21}
    weak = {**hand, "landmark_confidences": [0.1] * 21}
    frames = [{"timestamp": 0.033, "interactions": [], "objects": [], "right_hand": hand},   # out of order
              {"timestamp": 0.0, "interactions": [], "objects": []},
              {"timestamp": 59.9, "interactions": [], "objects": [], "right_hand": hand},
              {"timestamp": 93.1, "interactions": [], "objects": [], "right_hand": hand},    # past the chunk: unplaceable
              {"timestamp": 0.5, "interactions": [], "objects": [], "left_hand": hand, "right_hand": weak}]  # second chunk
    (tmp_path / "hands.json").write_text(json.dumps({"frames": frames}), encoding="utf-8")
    (tmp_path / "metadata.json").write_text(json.dumps({"chunks": [{"duration": 60.0}, {"duration": 60.0}]}), encoding="utf-8")
    (tmp_path / "camera_intrinsics.json").write_text(json.dumps({"image_width": 1920, "image_height": 1080}), encoding="utf-8")
    stats = assetzen_hands_to_jsonl(tmp_path, tmp_path / "out.jsonl", clip_id="c")
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["t_s"] for r in rows] == [0.033, 59.9, 60.5]
    assert "left_keypoints_2d" in rows[2] and "right_keypoints_2d" not in rows[2]
    assert np.allclose(rows[0]["right_keypoints_2d"], right_hand_at(3.0), atol=1e-4)
    assert (stats["dropped_bad_timestamp"], stats["dropped_low_confidence"], stats["chunks_in_file"]) == (1, 1, 2)


def test_cli_gives_same_named_videos_distinct_clip_ids():
    from pathlib import Path
    from egoannot.cli import clip_ids
    vids = [Path("d/session_001/left_video.mp4"), Path("d/session_002/left_video.mp4"), Path("d/extra/other.mp4")]
    assert list(clip_ids(vids).values()) == ["session_001", "session_002", "other"]


def test_gemini_boxes_are_converted_and_malformed_ones_rejected():
    assert annotate._box([100, 200, 500, 600]) == [0.2, 0.1, 0.6, 0.5]
    assert annotate._box([500, 200, 100, 600]) is None            # ymax < ymin
    assert annotate._box([0, 0, 1200, 600]) is None               # off the 0-1000 scale
    assert annotate._box([0, 0, 10, 10], min_area=0.004) is None  # too small to be the wearer's hand
    assert annotate._box([]) is None


class BlindHands:
    """A tracker that never sees a hand, like MediaPipe on the packing footage."""
    name = "blind"

    def process(self, t_s, frame_bgr):
        return []

    def close(self):
        pass


def _one_step(prompt, schema, seen):
    hand = [600, 300, 900, 500]
    if schema.__name__ == "GroundOut":
        return {"frames": [{"left_hand_visible": False, "left_hand_box": [], "right_hand_visible": s,
                            "right_hand_box": hand if s else [], "object_name": "block",
                            "object_box": [400, 300, 600, 500]} for s in seen]}
    if schema.__name__ == "ChunkOut":
        return {"segments": [_seg("S", "E")]} if "to 6.5s" in prompt else {"segments": []}
    return scripted_vlm(prompt, schema)


def test_hand_missed_by_tracker_but_located_by_gemini_is_accepted_with_reduced_confidence(tmp_path, video):
    cfg = mock_cfg(tmp_path)
    cfg.segment.require_hands = False
    client = MockClient(lambda p, s: _one_step(p, s, [True, True, False]))
    ann = annotate_clip(video, cfg, tmp_path / "out", client=client, hand_backend=BlindHands())
    seg = ann.segments[0]
    checks = {c.name: c.status for c in seg.checks}
    assert checks["hand_presence"] == "warn" and len(seg.grounding) == 3
    assert seg.grounding[0].right_hand == [0.3, 0.6, 0.5, 0.9] and seg.grounding[0].object_box == [0.3, 0.4, 0.5, 0.6]
    assert seg.grounding[2].right_hand is None
    assert ann.stats["grounded"] == 1 and ann.stats["escalated"] == 0, "a grounded segment must not also buy a second opinion"
    assert not any("automatic check disagreed" in p for p in client.calls)


def test_hand_that_gemini_cannot_locate_either_stays_failed_and_goes_to_second_opinion(tmp_path, video):
    cfg = mock_cfg(tmp_path)
    cfg.segment.require_hands = False
    client = MockClient(lambda p, s: _one_step(p, s, [True, False, False]))
    ann = annotate_clip(video, cfg, tmp_path / "out", client=client, hand_backend=BlindHands())
    seg = ann.segments[0]
    assert {c.name: c.status for c in seg.checks}["hand_presence"] == "fail" and seg.needs_review
    assert ann.stats["accepted_after_grounding"] == 0 and ann.stats["escalated"] == 1


def test_exhausted_quota_stops_the_clip_without_writing_an_annotation(tmp_path, video):
    from egoannot.vlm import QuotaExhausted, VLMResult

    class OutOfQuota:
        provider = "x"

        def generate(self, *a, **k):
            return VLMResult(None, error="429 free_tier per day", quota=True)

    cfg = mock_cfg(tmp_path)
    with pytest.raises(QuotaExhausted):
        annotate_clip(video, cfg, tmp_path / "out", client=OutOfQuota(), hand_backend=ScriptedHands())
    assert not list((tmp_path / "out").glob("*/annotation.json")), "a half-labelled clip must not be saved as if finished"


def test_request_budget_skips_optional_calls_but_still_writes_the_clip(tmp_path, video):
    cfg = mock_cfg(tmp_path)
    cfg.segment.require_hands = False
    cfg.vlm.max_requests = 3   # scene + two chunk calls use it all
    client = MockClient(lambda p, s: _one_step(p, s, [True, True, True]))
    ann = annotate_clip(video, cfg, tmp_path / "out", client=client, hand_backend=BlindHands())
    assert ann.stats["grounded"] == 0 and ann.stats["escalated"] == 0
    assert ann.segments and ann.segments[0].needs_review
    assert any("optional model calls" in n for n in ann.stats["notes"])
    assert (tmp_path / "out" / ann.meta.clip_id / "annotation.json").exists()


def test_per_minute_limit_is_waited_out_and_per_day_quota_is_not():
    from egoannot.vlm import classify_rate_limit
    minute = "429 RESOURCE_EXHAUSTED. You exceeded your current quota, please check your plan and billing details. Quota exceeded for metric: generate_content_free_tier_requests, limit: 5. Please retry in 41.2s."
    day = "429 RESOURCE_EXHAUSTED. please check your plan and billing details. Generate content requests per day limit exceeded on Free Tier. Please retry in 15h48m30.69s."
    assert classify_rate_limit(429, minute) == (True, False, 41.2)
    retry, daily, wait = classify_rate_limit(429, day)
    assert (retry, daily) == (False, True) and abs(wait - 56910.69) < 0.01
    assert classify_rate_limit(503, "unavailable") == (True, False, 0.0)
    assert classify_rate_limit(400, "bad request") == (False, False, 0.0)


# ---------- frame-level outputs ----------

def test_frame_level_metrics_count_frames_and_boundary_distance():
    gold = {"a": [{"start_s": 1, "end_s": 3}, {"start_s": 5, "end_s": 8}]}
    pred = {"a": [{"start_s": 1.05, "end_s": 3.0}, {"start_s": 5.0, "end_s": 7.0}]}
    out = evaluate(pred, gold, fps=30.0)
    # 240 frames; wrong ones are the 2 frames before the late start and the 30 after the early end
    assert out["frame_accuracy"] == pytest.approx(1 - 32 / 240, abs=1e-3)
    b = out["boundary_error_frames"]
    assert b["matched_gold_boundaries"] == 4 and b["median"] == pytest.approx(1.5) and b["within_3_frames"] == 0.75
    assert evaluate(gold, gold)["frame_accuracy"] == 1.0


def test_frames_table_says_which_step_and_hand_action_each_frame_has(tmp_path, video):
    out = tmp_path / "out"
    ann = annotate_clip(video, mock_cfg(tmp_path), out, client=MockClient(scripted_vlm), hand_backend=ScriptedHands())
    export_dataset(out)
    frames = pd.read_parquet(out / "annotations" / "frames.parquet")
    assert len(frames) == len(pd.read_parquet(out / "annotations" / "hands.parquet"))
    seg = ann.segments[0]
    inside = frames[(frames["frame"] >= seg.start_frame) & (frames["frame"] < seg.end_frame)]
    assert len(inside) > 10 and set(inside["segment_id"]) == {seg.segment_id}
    assert set(inside["right_verb"]) == {"move"} and inside["right_visible"].all() and not inside["left_visible"].any()
    assert inside["right_aperture"].notna().all() and inside["right_speed"].notna().all()
    before = frames[frames["frame"] < seg.start_frame]
    assert before["segment_id"].isna().all() and before["instruction"].isna().all()
    dark = frames[(frames["t_s"] > DARK[0] + 0.3) & (frames["t_s"] < DARK[1] - 0.3)]
    assert not dark["usable"].any() and frames[frames["t_s"] < 6.0]["usable"].all()


def test_boundary_whose_event_does_not_reappear_at_full_frame_rate_is_kept_and_flagged(tmp_path, video):
    from egoannot.refine import snap_segments
    cfg = mock_cfg(tmp_path)
    cfg.refine.enabled = False
    cfg.analysis_fps = 10.0  # below the video's 30, so boundaries need the second, dense pass
    ann = annotate_clip(video, cfg, tmp_path / "out", client=MockClient(scripted_vlm), hand_backend=ScriptedHands())
    seg = ann.segments[0]
    before = (seg.start_s, seg.end_s)
    counts = snap_segments(ann.meta, ann.segments, ann.candidates, cfg, lambda: BlindHands())
    assert (seg.start_s, seg.end_s) == before and seg.start_snap == "kept" and seg.end_snap == "kept"
    assert counts["snapped"] == 0 and counts["kept"] == 2 * len(ann.segments)
    tracks = scripted_tracks(cfg)
    sig = hand_signals(tracks, None, 640 / 360, cfg.events)
    verify_segment(seg, tracks, sig, detect_events(tracks, sig, cfg.events), [], cfg)
    assert [c.status for c in seg.checks if c.name == "boundary_frame"] == ["warn"]


def test_one_hand_whose_left_right_label_flickers_stays_one_track():
    cfg = Config()
    t = np.arange(1.0, 5.9, 1 / 30)
    per_frame = []
    for k, x in enumerate(t):
        d = ScriptedHands().process(float(x), None)[0]
        if k % 7 in (2, 3):  # the tracker calls the same hand "left" on two frames in every seven
            d = {**d, "side": "left", "conf": 0.7}
        per_frame.append([d])
    tracks = build_tracks(t, per_frame, cfg.hands)
    assert tracks.visible("right").all() and not tracks.visible("left").any()
    assert not tracks.interp["right"].any(), "nothing had to be filled in: every frame was seen"


def test_changing_how_tracks_are_joined_reuses_the_cached_detections(tmp_path, video):
    from egoannot.pipeline import perceive
    cfg = mock_cfg(tmp_path)
    meta = probe(video, cfg.analysis_fps)
    first, _, _ = perceive(meta, cfg, tmp_path / "clip", ScriptedHands())
    cfg.hands.min_track_s = 99.0  # nothing survives as a track; the detections themselves are unchanged
    again, _, name = perceive(meta, cfg, tmp_path / "clip")  # no backend given: must come from the cache
    assert first.visible("right").sum() > 50 and again.visible("right").sum() == 0 and name == "scripted"


def test_annotated_video_is_written_and_readable(tmp_path, video):
    import cv2
    from egoannot.render import PANEL_H, render_clip
    out = tmp_path / "out"
    ann = annotate_clip(video, mock_cfg(tmp_path), out, client=MockClient(scripted_vlm), hand_backend=ScriptedHands())
    dest = render_clip(out, ann.meta.clip_id, width=480, start_s=2.0, end_s=6.0, every=1)
    cap = cv2.VideoCapture(str(dest))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == pytest.approx(120, abs=2)
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (480, 270 + PANEL_H)
    ok, frame = cap.read()
    assert ok and frame[270:].mean() < 80, "the caption panel under the video is dark"
    with pytest.raises(FileNotFoundError):
        render_clip(out, ann.meta.clip_id, video=tmp_path / "moved.mp4")


def test_tracker_views_are_two_overlapping_squares_and_duplicates_merge():
    assert view_boxes(1920, 1080, "tiles") == [(0, 0, 1080, 1080), (840, 0, 1920, 1080)]
    assert view_boxes(1920, 1080, "tiles+full")[-1] == (0, 0, 1920, 1080)
    assert view_boxes(1920, 1080, "full") == [(0, 0, 1920, 1080)]
    assert view_boxes(1080, 1920, "tiles") == [(0, 0, 1080, 1080), (0, 840, 1080, 1920)]
    assert view_boxes(1000, 1000, "tiles") == [(0, 0, 1000, 1000)], "a square frame is tracked whole"
    hand = right_hand_at(4.0)
    same = hand + 0.01  # the same hand found again in the other view, a hair away
    other = hand - np.array([0.4, 0.0])
    kept = merge_views([{"side": "right", "conf": 0.7, "kp": same}, {"side": "right", "conf": 0.9, "kp": hand},
                        {"side": "left", "conf": 0.8, "kp": other}], 16 / 9, 0.08)
    assert [d["conf"] for d in kept] == [0.9, 0.8]


# ---------- API keys ----------

def test_env_file_sets_the_new_key_and_keeps_the_old_one_as_fallback(tmp_path):
    from egoannot.vlm import gemini_keys, load_env_file
    f = tmp_path / ".env"
    f.write_text("# keys\nGEMINI_API_KEY = new-key\n", encoding="utf-8")
    env = {"GEMINI_API_KEY": "old-key"}
    assert set(load_env_file(f, env)) == {"GEMINI_API_KEY", "GEMINI_API_KEY_FALLBACK"}
    assert gemini_keys(env) == ["new-key", "old-key"]
    env = {"GEMINI_API_KEY": "old-key", "GEMINI_API_KEY_FALLBACK": "spare"}
    load_env_file(f, env)
    assert gemini_keys(env) == ["new-key", "spare"], "a fallback that is already named is left alone"
    assert load_env_file(tmp_path / "missing.env", {}) == [] and gemini_keys({"GOOGLE_API_KEY": "g"}) == ["g"]
    assert gemini_keys({"GEMINI_API_KEY": "same", "GEMINI_API_KEY_FALLBACK": "same"}) == ["same"]


def test_gemini_moves_to_the_fallback_key_when_the_first_is_out_of_daily_quota():
    pytest.importorskip("google.genai")
    from types import SimpleNamespace
    from google.genai import types
    from egoannot.annotate import SceneOut
    from egoannot.vlm import GeminiClient

    class Spent:
        def generate_content(self, **kw):
            e = RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded, limit: 20 per day. Please retry in 5h2m3.5s")
            e.code = 429
            raise e

    class Fresh:
        calls = 0

        def generate_content(self, **kw):
            Fresh.calls += 1
            text = SceneOut(environment="bench", venue="table", task="t", description="d", objects=[], pii_flags=[]).model_dump_json()
            return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=0))

    def client(first, second=None):
        c = GeminiClient.__new__(GeminiClient)
        c._thinking_level, c._types, c._active = "", types, 0
        c._clients = [SimpleNamespace(models=m) for m in (first, second) if m is not None]
        return c

    c = client(Spent(), Fresh())
    res = c.generate("m", "sys", "prompt", [], SceneOut, 100)
    assert res.data is not None and res.data.environment == "bench" and c._active == 1
    c.generate("m", "sys", "prompt", [], SceneOut, 100)
    assert Fresh.calls == 2, "later calls go straight to the key that works"
    only = client(Spent()).generate("m", "sys", "prompt", [], SceneOut, 100)
    assert only.data is None and only.quota, "with no key left the batch is told the quota is gone"


# ---------- SLAM ----------

def _slam_on_synthetic(tmp_path, duration, dark=None):
    import synth_scene as ss
    from egoannot.config import SlamConfig
    from egoannot.slam import run_slam
    vid = tmp_path / "walk.mp4"
    ss.write_video(vid, duration, dark)
    ss.write_intrinsics(tmp_path)
    return run_slam(probe(vid, 10.0), None, SlamConfig()), ss


def _score(res, ss, duration, seg):
    from egoannot.slam import align_sim3
    m = res["segment"] == seg
    est = res["pose"][m, :3, 3]
    gt = np.array([ss.camera_at(t, duration)[1] for t in res["t"][m]])
    s, R, tr = align_sim3(est, gt)
    ate = np.sqrt(np.mean(np.sum(((s * est @ R.T) + tr - gt) ** 2, 1)))
    path = np.sum(np.linalg.norm(np.diff(gt, axis=0), axis=1))
    rot = [np.degrees(np.arccos(np.clip((np.trace(ss.camera_at(t, duration)[0].T @ R @ res["pose"][k, :3, :3]) - 1) / 2, -1, 1)))
           for k, t in zip(np.flatnonzero(m), res["t"][m])]
    return ate / path, float(np.median(rot))


def test_slam_recovers_the_true_camera_path(tmp_path):
    res, ss = _slam_on_synthetic(tmp_path, 10.0)
    st = res["stats"]
    assert st["segments"] == 1 and st["tracked_frac"] >= 0.95, st
    assert st["intrinsics"].startswith("read from") and st["reprojection_rmse_px"] < 1.5
    rel_ate, rot = _score(res, ss, 10.0, 0)
    assert rel_ate < 0.01, f"position error {rel_ate:.2%} of the path"
    assert rot < 1.0, f"median rotation error {rot:.2f} degrees"
    assert len(res["points"]) > 200 and np.isfinite(res["points"]).all()


def test_slam_follows_head_turns_when_the_wearer_barely_moves(tmp_path):
    """Seated work: the head turns through about 56 degrees but moves only a few centimetres. Turning is
    recovered well; position is not asserted, because one camera cannot measure such small movement."""
    import synth_scene as ss
    ss.MOTION["style"] = "seated"
    try:
        res, ss = _slam_on_synthetic(tmp_path, 10.0)
        assert res["stats"]["tracked_frac"] >= 0.95 and res["stats"]["segments"] == 1
        m = res["segment"] == 0
        ks, ts = np.flatnonzero(m), res["t"][m]
        Rg0, Re0 = ss.camera_at(ts[0], 10.0)[0], res["pose"][ks[0], :3, :3]
        err = [np.degrees(np.arccos(np.clip((np.trace((Rg0.T @ ss.camera_at(t, 10.0)[0]).T @ (Re0.T @ res["pose"][k, :3, :3])) - 1) / 2, -1, 1)))
               for k, t in zip(ks, ts)]
        assert np.median(err) < 4.0, f"median head-turn error {np.median(err):.2f} degrees"
    finally:
        ss.MOTION["style"] = "walk"


def test_slam_starts_a_new_map_after_losing_track(tmp_path):
    from egoannot.slam import LOST
    res, ss = _slam_on_synthetic(tmp_path, 10.0, dark=(4.0, 5.0))
    assert res["stats"]["segments"] == 2
    in_dark = (res["t"] > 4.2) & (res["t"] < 4.9)
    assert (res["status"][in_dark] == LOST).all(), "nothing is located while the screen is dark"
    for g in (0, 1):
        assert _score(res, ss, 10.0, g)[0] < 0.02


def test_bundle_adjustment_pulls_disturbed_cameras_and_points_back():
    from egoannot.slam import bundle_adjust, project
    rng = np.random.default_rng(3)
    K = np.array([[500.0, 0, 320], [0, 500.0, 180], [0, 0, 1]])
    X = rng.uniform([-2, -1, 4], [2, 1, 8], size=(80, 3))
    Rs = np.stack([cv2_rot(np.radians(3 * k)) for k in range(5)])
    ts = np.array([[-0.3 * k, 0.0, 0.0] for k in range(5)])
    cam, pt, uv = [], [], []
    for c in range(5):
        u, _ = project(K, Rs[c], ts[c], X)
        cam += [c] * len(X)
        pt += list(range(len(X)))
        uv += list(u)
    cam, pt, uv = np.array(cam), np.array(pt), np.array(uv)
    fixed = np.array([True, True, False, False, False])
    Rn, tn = Rs.copy(), ts + np.r_[[[0, 0, 0]] * 2, rng.normal(0, 0.05, (3, 3))]
    Xn = X + rng.normal(0, 0.05, X.shape)
    _, _, _, before = bundle_adjust(K, Rn, tn, Xn, cam, pt, uv, fixed, iters=0)
    R2, t2, X2, after = bundle_adjust(K, Rn, tn, Xn, cam, pt, uv, fixed, iters=20)
    assert before > 3 and after < 0.05, (before, after)
    assert np.allclose(t2, ts, atol=1e-3) and np.allclose(X2, X, atol=1e-2)


def cv2_rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def test_hand_mask_covers_the_hand_and_the_forearm_behind_it():
    from egoannot.slam import hand_mask
    kp = right_hand_at(4.0)  # image-normalised keypoints of the scripted hand
    m = hand_mask((360, 640), [kp], 1.3)
    px = kp * [640, 360]
    cx, cy = px.mean(axis=0).astype(int)
    assert m[cy, cx] == 0, "the hand itself is masked"
    arm = (px[0] + (px[0] - px[9]) * 2).astype(int)
    if 0 <= arm[0] < 640 and 0 <= arm[1] < 360:
        assert m[arm[1], arm[0]] == 0, "the forearm behind the wrist is masked"
    assert m[5, 5] == 255 and m.mean() > 200, "the rest of the scene stays usable"


def test_hand_size_gives_its_distance_from_the_camera():
    from egoannot.slam import hand_distance
    K = np.array([[500.0, 0, 320], [0, 500.0, 180], [0, 0, 1]])
    kp3d = np.zeros((21, 3))
    for j, (x, y) in {0: (0, 0.09), 5: (-0.035, 0), 9: (0, -0.005), 13: (0.02, 0), 17: (0.04, 0.01)}.items():
        kp3d[j] = [x, y, 0]
    for depth in (0.4, 0.6):  # a flat hand facing the camera at this distance
        px = kp3d[:, :2] * 500 / depth + [320, 180]
        assert hand_distance(px / [640, 360], kp3d, K, 640, 360) == pytest.approx(depth, rel=0.02)


def test_slam_files_follow_the_standard_formats(tmp_path):
    from egoannot.slam import load_slam, save_slam
    res, _ = _slam_on_synthetic(tmp_path, 6.0)
    meta = probe(tmp_path / "walk.mp4", 10.0)
    files = save_slam(res, tmp_path / "clip", meta)
    rows = [l.split() for l in files["trajectory"].read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
    assert len(rows) == int((res["status"] > 0).sum()) and all(len(r) == 8 for r in rows)
    q = np.array([[float(v) for v in r[4:]] for r in rows])
    assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-4), "quaternions are unit length"
    ply = files["map"].read_text(encoding="utf-8").splitlines()
    n = int(next(l for l in ply if l.startswith("element vertex")).split()[-1])
    assert n == len(res["points"]) and len(ply) == ply.index("end_header") + 1 + n
    back = load_slam(tmp_path / "clip")
    assert back["stats"]["segments"] == res["stats"]["segments"] and np.allclose(back["pose"], res["pose"], equal_nan=True)


def test_slam_inside_a_run_feeds_the_frames_table_and_the_video(tmp_path):
    import shutil
    import synth_scene as ss
    from egoannot.render import render_clip
    src = tmp_path / "walk"
    src.mkdir()
    ss.write_video(src / "walk.mp4", 6.0)
    ss.write_intrinsics(src)
    cfg = mock_cfg(tmp_path)
    cfg.slam.enabled = True
    cfg.segment.require_hands = False
    out = tmp_path / "out"
    ann = annotate_clip(src / "walk.mp4", cfg, out, client=MockClient(scripted_vlm), hand_backend=ScriptedHands())
    assert ann.stats["slam"]["segments"] == 1 and (out / "walk" / "map.ply").exists()
    export_dataset(out)
    frames = pd.read_parquet(out / "annotations" / "frames.parquet")
    located = frames[frames["slam_located"]]
    assert len(located) > 0.9 * len(frames) / 3, "about one frame in three lines up with a 10-per-second SLAM frame"
    assert located[["cam_x", "cam_y", "cam_z", "cam_qw"]].notna().all().all()
    assert frames[~frames["slam_located"]]["cam_x"].isna().all()
    dest = render_clip(out, "walk", width=480, every=3)
    assert dest.exists() and dest.stat().st_size > 10000
    shutil.rmtree(src)


# ---------- Annotation Studio (local web interface) ----------

@pytest.fixture()
def studio(tmp_path, video):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from egoannot.studio.server import create_app
    root = tmp_path / "studio"
    (root / "samples" / "clip_a").mkdir(parents=True)
    vid = root / "samples" / "clip_a" / "clip_a.mp4"
    vid.write_bytes(video.read_bytes())
    annotate_clip(vid, mock_cfg(tmp_path), root / "output", client=MockClient(scripted_vlm), hand_backend=ScriptedHands())
    return TestClient(create_app(root)), root


def test_studio_lists_clips_and_serves_every_annotation_type(studio):
    client, _ = studio
    status = client.get("/api/status").json()
    built = [l["id"] for l in status["layers"] if l["status"] == "built"]
    planned = [l["id"] for l in status["layers"] if l["status"] == "planned"]
    assert built == ["actions", "hands", "scene", "slam", "quality"] and planned == ["objects", "gaze", "audio", "intent"]
    clips = client.get("/api/clips").json()
    assert [c["id"] for c in clips] == ["clip_a"] and clips[0]["accepted"] == 2
    d = client.get("/api/clips/clip_a").json()
    assert len(d["segments"]) == 2 and d["video"] and d["files"]["annotation.json"] and not d["has_slam"]
    tr = client.get("/api/clips/clip_a/tracks").json()
    assert len(tr["t"]) == len(tr["right"]) and any(k is not None and len(k) == 42 for k in tr["right"])
    assert all(k is None for k in tr["left"]), "the scripted clip has only a right hand"
    sig = client.get("/api/clips/clip_a/signals").json()
    assert {"right_aperture", "right_speed", "brightness", "sharpness", "camera_speed"} <= set(sig)
    assert client.get("/api/clips/clip_a/slam").status_code == 404, "no 3D map until one is made"
    src = client.get("/api/sources").json()
    assert src[0]["id"] == "clip_a" and src[0]["annotated"] and src[0]["origin"] == "sample"


def test_studio_video_supports_seeking_and_files_are_whitelisted(studio):
    client, root = studio
    size = (root / "samples" / "clip_a" / "clip_a.mp4").stat().st_size
    r = client.get("/api/clips/clip_a/video", headers={"Range": "bytes=100-199"})
    assert r.status_code == 206 and r.headers["content-range"] == f"bytes 100-199/{size}" and len(r.content) == 100
    assert client.get("/api/clips/clip_a/video", headers={"Range": f"bytes={size + 10}-"}).status_code == 416
    assert client.get("/api/clips/clip_a/files/annotation.json").status_code == 200
    for bad in ("perception.npz", "..%2F..%2Fsecret.txt", "annotation.json.bak"):
        assert client.get(f"/api/clips/clip_a/files/{bad}").status_code == 404
    assert client.get("/api/clips/..%2Foutput/tracks").status_code == 404
    assert client.get("/api/clips/nope").status_code == 404


def test_video_clock_follows_real_frame_times_across_a_recording_gap(tmp_path, video):
    from egoannot.video import frame_times, probe, video_time
    meta = probe(video, 30)
    pts = frame_times(meta, tmp_path)
    assert len(pts) == meta.n_frames and np.all(np.diff(pts) > 0)
    assert np.allclose(pts, np.arange(meta.n_frames) / meta.fps, atol=0.002), "a steady video: both clocks agree"
    assert (tmp_path / "frame_times.npz").exists() and np.array_equal(frame_times(meta, tmp_path), pts), "cached"
    away = meta.model_copy(update={"path": "somewhere/else/clip_a.mp4"})
    assert np.array_equal(frame_times(away, tmp_path), pts), "the cached table is used when the video is not reachable"
    # a phone recording that paused for 30 s after frame 3: frames 4+ play 30 s later than index / fps says
    gappy = np.array([0, 1, 2, 3, 3 + 900, 4 + 900, 5 + 900]) / 30.0
    assert video_time(gappy, 5 / 30, 30) == pytest.approx(gappy[5])
    assert video_time(gappy, 3.5 / 30, 30) == pytest.approx(gappy[3] + 0.5 / 30, abs=1e-3), "a held frame is not stretched over the gap"
    assert video_time(None, 1.25, 30) == 1.25


def test_a_partial_download_is_as_long_as_the_frames_that_decode(video):
    from egoannot.video import probe, trim_to_decoded
    meta = probe(video, 10)
    header_says = meta.model_copy(update={"n_frames": meta.n_frames * 5, "duration_s": meta.duration_s * 5})
    t = np.arange(0, meta.duration_s, 0.1)  # tracking reached the real end of the file
    fixed, note = trim_to_decoded(header_says, t)
    assert abs(fixed.duration_s - meta.duration_s) < 0.2 and "partial download" in note
    same, none = trim_to_decoded(meta, t)
    assert same == meta and none == "", "a complete file is left alone"


def test_studio_sends_frame_times_and_says_why_a_step_is_unlabelled(studio):
    from egoannot.studio.server import label_note
    client, _ = studio
    d = client.get("/api/clips/clip_a").json()
    assert len(d["frame_pts"]) == d["meta"]["n_frames"]
    notes = ["chunk 0 (0.0-30.0s): no VLM configured: model-free boundaries, unlabeled",
             "chunk 1 (30.0-60.0s): VLM call failed (504 deadline exceeded): model-free boundaries, unlabeled",
             "chunk 2 (60.0-90.0s): VLM call failed (429 RESOURCE_EXHAUSTED quota): model-free boundaries, unlabeled"]
    assert "switched off" in label_note(notes, 5, 9)
    assert "504 deadline exceeded" in label_note(notes, 35, 40)
    assert "quota" in label_note(notes, 61, 70)
    assert label_note([], 1, 2) == "Not labelled."


def test_studio_serves_thumbnails_for_clips_and_sources(studio):
    client, _ = studio
    for url in ("/api/clips/clip_a/thumb", "/api/sources/clip_a/thumb"):
        r = client.get(url)
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8", url
    assert client.get("/api/clips").json()[0]["video"] is True
    assert client.get("/api/sources/nope/thumb").status_code == 404
    assert client.get("/api/clips/nope/thumb").status_code == 404


def test_studio_job_lists_only_the_stages_it_will_run():
    from egoannot.studio.jobs import Job, JobRunner
    run = lambda *a: Job(id="x", kind="annotate", title="", clip="c", args=["run", "samples/c", *a])  # noqa: E731
    assert JobRunner.stages(run("--provider", "none", "--no-slam")) == ["Tracking hands", "Finding faces to blur", "Cutting steps"]
    assert JobRunner.stages(run("--provider", "gemini", "--slam")) == [
        "Tracking hands", "Finding faces to blur", "Describing the scene", "Labelling steps", "Checking flagged steps", "Mapping the scene (SLAM)"]
    assert JobRunner.stages(Job(id="y", kind="render", title="", clip="c", args=[])) == ["Finding faces to blur", "Rendering the annotated video"]


def test_studio_upload_becomes_a_runnable_source(studio, video):
    client, root = studio
    r = client.post("/api/upload", files={"file": ("my clip.mp4", video.read_bytes(), "video/mp4")})
    assert r.status_code == 200 and r.json()["id"] == "my_clip" and r.json()["origin"] == "upload"
    assert (root / "uploads" / "my_clip" / "my_clip.mp4").exists()
    again = client.post("/api/upload", files={"file": ("my clip.mp4", video.read_bytes(), "video/mp4")}).json()
    assert again["id"] == "my_clip_2", "a second upload of the same name never overwrites the first"
    assert client.post("/api/upload", files={"file": ("notes.txt", b"hello", "text/plain")}).status_code == 400


def test_studio_runs_a_job_reports_progress_and_can_cancel(studio):
    import time
    client, root = studio
    assert client.post("/api/jobs", json={"kind": "annotate", "source": "samples/missing"}).status_code == 400
    job = client.post("/api/jobs", json={"kind": "render", "clip": "clip_a"}).json()
    assert job["status"] in ("queued", "running") and job["clip"] == "clip_a"
    assert client.post("/api/jobs", json={"kind": "slam", "clip": "clip_a"}).status_code == 409, "one job per clip at a time"
    seen_progress = False
    for _ in range(240):
        j = client.get(f"/api/jobs/{job['id']}").json()
        seen_progress |= bool(j["progress"].get("total"))
        if j["status"] not in ("queued", "running"):
            break
        time.sleep(0.5)
    assert j["status"] == "done", j
    assert seen_progress, "progress was reported while rendering"
    assert client.get("/api/clips/clip_a").json()["files"]["annotated.mp4"]
    second = client.post("/api/jobs", json={"kind": "render", "clip": "clip_a"}).json()
    cancelled = client.post(f"/api/jobs/{second['id']}/cancel").json()
    for _ in range(60):
        if client.get(f"/api/jobs/{second['id']}").json()["status"] == "cancelled":
            break
        time.sleep(0.5)
    assert client.get(f"/api/jobs/{second['id']}").json()["status"] == "cancelled", cancelled


def test_progress_updates_never_stop_a_run_when_the_file_is_locked(tmp_path, monkeypatch):
    import os
    from egoannot.progress import ProgressFile
    pf = ProgressFile(tmp_path / "p.json", every_s=0)
    pf("Tracking hands", 1, 10)
    def locked(*a, **k):
        raise PermissionError("[WinError 5] Access is denied")
    monkeypatch.setattr(os, "replace", locked)
    pf("Tracking hands", 2, 10)  # must not raise
    monkeypatch.undo()
    pf("Tracking hands", 3, 10)
    assert '"done": 3' in (tmp_path / "p.json").read_text(encoding="utf-8")


# ---------------------------------------------------------------- phase 1: privacy, health, review, robot exports
def test_faces_are_blurred_held_between_samples_and_never_taken_from_the_wearers_hands():
    from egoannot.privacy import FaceTrack, _off_hands, blur
    img = np.full((100, 200, 3), 0, np.uint8)
    img[:, ::2] = 255  # a fine pattern a blur must destroy
    out = blur(img, np.array([[0.4, 0.4, 0.6, 0.6]]))
    face, outside = out[40:60, 80:120], out[:, :40]
    assert face.std() < img[40:60, 80:120].std() / 3, "the face region is blurred"
    assert np.array_equal(outside, img[:, :40]), "the rest of the frame is untouched"
    tr = FaceTrack(np.array([0.0, 0.1, 0.2]), np.array([1]), np.array([[0.1, 0.1, 0.2, 0.2]]), np.array([0.9]), "yunet")
    assert len(tr.boxes_at(0.05)) == 1 and len(tr.boxes_at(0.3)) == 1 and len(tr.boxes_at(0.6)) == 0

    class Tracks:  # a right hand around x 0.4-0.5, y 0.6-0.7
        t = np.array([0.0])
        kp = {"left": np.full((1, 21, 2), np.nan), "right": np.linspace([0.4, 0.6], [0.5, 0.7], 21)[None]}
    boxes = np.array([[0.42, 0.62, 0.48, 0.68], [0.05, 0.05, 0.1, 0.1]])  # one on the hand, one a bystander
    kept, _ = _off_hands(boxes, np.array([0.9, 0.9]), Tracks, 0.0)
    assert kept.tolist() == [[0.05, 0.05, 0.1, 0.1]]


def test_recording_health_flags_gaps_the_real_frame_rate_and_partial_downloads():
    from egoannot.video import health_from_pts
    steady = np.arange(300) / 30.0
    h = health_from_pts(steady, 30.0, 300)
    assert h["ok"] and [c["status"] for c in h["checks"]] == ["ok", "ok", "ok"]
    gappy = np.concatenate([np.arange(100) / 30.0, 100 / 30.0 + 30.0 + np.arange(200) / 30.0])
    h = health_from_pts(gappy, 300 / (300 / 30.0 + 30.0), 1000)
    by = {c["name"]: c for c in h["checks"]}
    assert by["Frame timing"]["status"] == "bad" and "30.0 s" in by["Frame timing"]["detail"]
    assert by["Frame rate"]["status"] == "warn" and "30.00 fps" in by["Frame rate"]["detail"]
    assert by["Length"]["status"] == "warn" and "partial download" in by["Length"]["detail"]
    assert health_from_pts(np.array([]), 30.0, 0)["ok"] is False


def test_review_is_versioned_applied_everywhere_and_groups_episodes(studio):
    from egoannot.export import export_dataset
    from egoannot.review import apply_review, hierarchy, load_review
    from egoannot.schema import EpisodeAnnotation
    client, root = studio
    d = client.get("/api/clips/clip_a").json()
    assert d["review"]["version"] == 0 and len(d["hierarchy"]["episodes"]) >= 1
    s1, s2 = d["segments"]
    body = {"base_version": 0, "steps": {s1["segment_id"]: {"decision": "rejected"},
                                          s2["segment_id"]: {"decision": "accepted", "instruction": "fixed words", "start_s": s2["start_s"] + 0.2},
                                          "nope": {"decision": "accepted"}}, "tasks": {"e0": "my task"}}
    r = client.post("/api/clips/clip_a/review", json=body)
    assert r.status_code == 200 and r.json()["review"]["version"] == 1
    assert "nope" not in r.json()["review"]["steps"], "entries for steps that do not exist are dropped"
    assert client.post("/api/clips/clip_a/review", json={**body, "base_version": 0}).status_code == 409, "a stale save is refused"
    summary = client.get("/api/clips").json()[0]
    assert summary["steps"] == 1 and summary["accepted"] == 1 and summary["reviewed"]
    a = EpisodeAnnotation.model_validate_json((root / "output/clip_a/annotation.json").read_text(encoding="utf-8"))
    segs = apply_review(a, load_review(root / "output/clip_a"))
    assert [s.instruction for s in segs] == ["fixed words"] and segs[0].boundary_source == "human" and not segs[0].needs_review
    assert segs[0].start_s == pytest.approx(s2["start_s"] + 0.2) and segs[0].start_frame == round(segs[0].start_s * a.meta.fps)
    assert a.segments[0].instruction == s1["instruction"], "the machine's annotation is never changed"
    h = hierarchy(a, segs, load_review(root / "output/clip_a"))
    assert h["episodes"][0]["task"] == "my task" and h["episodes"][0]["status"] == "ready"
    summary = export_dataset(root / "output", csv=True)
    acts = pd.read_parquet(root / "output/annotations/actions.parquet")
    assert acts["segment_id"].tolist() == [s2["segment_id"]] and bool(acts["human_reviewed"][0]) and bool(acts["human_edited"][0])
    eps = pd.read_parquet(root / "output/annotations/episodes.parquet")
    assert eps["task"].tolist()[0] == "my task" and summary["human_review"] == {"reviewed_clips": 1, "accepted": 1, "rejected": 1, "edited": 1}
    assert (root / "output/annotations/atomic_actions.csv").exists()
    vs = client.get("/api/clips/clip_a/review/versions").json()
    assert [v["version"] for v in vs] == [1] and vs[0]["rejected"] == 1
    back = client.post("/api/clips/clip_a/review/restore/1").json()
    assert back["review"]["version"] == 2 and back["review"]["steps"] == r.json()["review"]["steps"]


def test_lerobot_and_mcap_exports_are_readable_and_follow_the_review(studio):
    import json as _json
    from mcap.reader import make_reader
    from egoannot.robotdata import STATE_NAMES, export_lerobot, export_mcap
    client, root = studio
    res = export_lerobot(root / "output", include="all")
    lr = Path(res["path"])
    info = _json.loads((lr / "meta/info.json").read_text(encoding="utf-8"))
    assert info["codebase_version"] == "v2.1" and info["total_episodes"] == res["episodes"] >= 1
    df = pd.read_parquet(lr / "data/chunk-000/episode_000000.parquet")
    assert len(df["observation.state"][0]) == len(STATE_NAMES) == info["features"]["observation.state"]["shape"][0]
    assert df["frame_index"].tolist() == list(range(len(df))) and np.allclose(df["action"][0], df["observation.state"][1])
    cap = cv2.VideoCapture(str(lr / "videos/chunk-000/observation.images.head/episode_000000.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(df), "one video frame per data row"
    cap.release()
    tasks = [_json.loads(x) for x in (lr / "meta/tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert tasks and Path(res["zip"]).exists()
    path = export_mcap(root / "output", "clip_a")
    with path.open("rb") as f:
        topics = {ch.topic for _, ch, _ in make_reader(f).iter_messages()}
    assert {"/robophi/hands", "/robophi/step", "/robophi/event", "/robophi/episode", "/camera/head/compressed"} <= topics
    ds = client.get("/api/dataset").json()
    names = [f["name"] for f in ds["robot"]]
    assert "mcap/clip_a.mcap" in names and any(n.startswith("lerobot/") for n in names)
    assert client.get("/api/dataset/files/mcap/clip_a.mcap").status_code == 200
    assert client.get("/api/dataset/files/mcap/..%2F..%2Fclip_a%2Fannotation.json").status_code == 404


def test_studio_serves_faces_health_and_blurred_thumbnails(studio):
    client, root = studio
    d = client.get("/api/clips/clip_a").json()
    assert d["has_faces"] and d["health"]["ok"]
    f = client.get("/api/clips/clip_a/faces").json()
    assert f["kind"] in ("yunet", "haar") and len(f["t"]) > 0
    h = client.get("/api/sources/clip_a/health").json()
    assert [c["name"] for c in h["checks"]] == ["Frame timing", "Frame rate", "Length"]
    assert client.get("/api/clips/clip_a/thumb").headers["content-type"] == "image/jpeg"
    job = client.post("/api/jobs", json={"kind": "faces", "clip": "clip_a"}).json()
    assert job["stages"] == ["Finding faces to blur"]
    client.post(f"/api/jobs/{job['id']}/cancel")


# ---------------------------------------------------------------- gold labels and accuracy
def test_gold_steps_need_a_complete_review_and_score_the_machine_not_the_review(studio):
    from egoannot.gold import evaluate_gold, load_gold
    from egoannot.review import apply_review, load_review
    from egoannot.schema import EpisodeAnnotation
    client, root = studio
    d = client.get("/api/clips/clip_a").json()
    s1, s2 = d["segments"]
    r = client.post("/api/clips/clip_a/gold/steps")
    assert r.status_code == 400 and "2 steps still to accept or reject" in r.json()["detail"]
    gap = (s1["end_s"] + s2["start_s"]) / 2
    body = {"base_version": 0, "steps": {s1["segment_id"]: {"decision": "accepted"}, s2["segment_id"]: {"decision": "rejected"}},
            "added": {"h1": {"start_s": s2["start_s"], "end_s": s2["end_s"], "instruction": ""},
                      "bad id": {"start_s": 0, "end_s": 1}, "h2": {"start_s": gap, "end_s": gap + 0.01}}}
    rv = client.post("/api/clips/clip_a/review", json=body).json()["review"]
    assert list(rv["added"]) == ["h1"], "bad ids and too-short spans are dropped"
    assert client.post("/api/clips/clip_a/gold/steps").status_code == 400, "an added step needs an instruction"
    body = {**body, "base_version": 1, "added": {"h1": {"start_s": s2["start_s"], "end_s": s2["end_s"], "instruction": "the step it missed"}}}
    client.post("/api/clips/clip_a/review", json=body)
    g = client.post("/api/clips/clip_a/gold/steps").json()
    assert g["steps"]["n"] == 2 and g["steps"]["review_version"] == 2
    a = EpisodeAnnotation.model_validate_json((root / "output/clip_a/annotation.json").read_text(encoding="utf-8"))
    segs = apply_review(a, load_review(root / "output/clip_a"))
    assert [s.segment_id for s in segs] == [s1["segment_id"], "h1"] and segs[1].boundary_source == "human" and not segs[1].needs_review
    items = load_gold(root / "output/clip_a")["steps"]["items"]
    assert [(x["source"], x["label_changed"]) for x in items] == [("machine", False), ("added", False)]
    res = evaluate_gold(root / "output")
    st = res["steps"]
    # the machine's own two steps against gold: s1 matches itself, s2's span matches h1 (same span, words aside)
    assert st["segment"]["tp"] == 2 and st["segment"]["pred"] == 2 and st["segment"]["gold"] == 2
    assert st["labels"] == {**st["labels"], "machine_steps": 2, "rejected": 1, "kept": 1, "label_kept": 1, "added": 1,
                            "kept_rate": 0.5, "label_kept_rate": 1.0, "missed_rate": 0.5}
    assert st["boundary_0.3s"]["recall"] == 1.0
    assert client.get("/api/clips/clip_a").json()["gold"]["steps"]["n"] == 2


def test_hand_spot_check_uses_fixed_frames_and_scores_found_hands_and_point_error(studio):
    from egoannot.gold import POINTS, evaluate_gold
    client, root = studio
    h = client.get("/api/clips/clip_a/gold/hands").json()
    frames = h["frames"]
    assert 1 <= len(frames) <= 20 and h["points"][0] == "wrist"
    assert [f["frame"] for f in client.get("/api/clips/clip_a/gold/hands").json()["frames"]] == [f["frame"] for f in frames], "frames are fixed once made"
    assert all(f["machine"]["left"] is None for f in frames), "the scripted clip has only a right hand"
    f = next(f for f in frames if f["machine"]["right"])
    img = client.get(f"/api/clips/clip_a/gold/frames/{f['i']}")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    pts = [[x, y, False] for x, y in f["machine"]["right"]]
    pts[0][0] = min(1.0, pts[0][0] + 0.01)  # the person puts the wrist 1% of the width further right
    pts[5][2] = True                          # and the little fingertip is covered: not scored
    ans = {"left": {"visible": True, "points": [[0.2, 0.5, False]] * len(POINTS)}, "right": {"visible": True, "points": pts}}
    assert client.post(f"/api/clips/clip_a/gold/hands/{f['i']}", json={"left": {"visible": True}, "right": {"visible": False}}).status_code == 400
    r = client.post(f"/api/clips/clip_a/gold/hands/{f['i']}", json=ans).json()
    assert r["hands_checked"] == 1 and r["answer"]["from_machine"] is True
    other = next(x for x in frames if x["i"] != f["i"])
    client.post(f"/api/clips/clip_a/gold/hands/{other['i']}", json={"left": {"visible": False}, "right": {"visible": False}, "from_machine": False})
    hs = evaluate_gold(root / "output")["hands"]
    W = client.get("/api/clips/clip_a").json()["meta"]["width"]
    fp_other = 1 if other["machine"]["right"] else 0
    assert hs["frames_checked"] == 2 and hs["hands_in_view"] == 2 and hs["found"] == 0.5, "the left hand was there and the machine missed it"
    assert hs["false_hands"] == round(fp_other / (1 + fp_other), 4)
    assert hs["point_error_px"]["points"] == 5 and hs["per_point_median_px"]["wrist"] == pytest.approx(0.01 * W, abs=0.6)
    assert hs["per_point_median_px"]["thumb tip"] == 0 and hs["per_point_median_px"]["little tip"] is None
    assert hs["point_error_px_from_scratch"]["frames"] == 1 and hs["point_error_px_from_scratch"]["points"] == 0
    acc = client.get("/api/accuracy").json()
    assert acc["clips"] == 1 and acc["steps"] is None and acc["hands"]["found"] == 0.5
