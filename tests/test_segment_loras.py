"""Per-segment LoRA stacks: timeline parsing, cache identity and model cloning.

The timeline field is optional on purpose: a project saved before it existed must
keep rendering exactly as it does today, and its persistent caches must stay
valid, so every assertion here also pins that "no stack" means "no change".
"""

from __future__ import annotations

import contextlib
import sys
import types

import pytest


@contextlib.contextmanager
def _comfy_stubs():
    """Provide throwaway `folder_paths` / `comfy` stand-ins, then remove every trace.

    `director.plan` imports ComfyUI's `folder_paths` and reaches `comfy.utils`
    through `lib.image_prep` while importing, but the parsing, identity and
    cloning paths under test only call into them at render time. The stand-ins -
    and every module this pulled in - are removed again on exit, because leaving a
    `comfy` stub or a half-imported plan behind would change how every later test
    module behaves in a suite that runs without ComfyUI.
    """
    before = set(sys.modules)
    if "folder_paths" not in sys.modules:
        stub = types.ModuleType("folder_paths")
        stub.get_input_directory = lambda: "/tmp"
        stub.get_output_directory = lambda: "/tmp"
        stub.get_temp_directory = lambda: "/tmp"
        stub.models_dir = "/tmp/models"
        stub.get_full_path = lambda kind, name: None
        sys.modules["folder_paths"] = stub
    if "comfy" not in sys.modules:
        comfy = types.ModuleType("comfy")
        utils = types.ModuleType("comfy.utils")
        utils.common_upscale = lambda samples, *args, **kwargs: samples
        utils.load_torch_file = lambda *args, **kwargs: {}
        comfy.utils = utils
        comfy.sd = types.ModuleType("comfy.sd")
        sys.modules["comfy"] = comfy
        sys.modules["comfy.utils"] = utils
    try:
        yield
    finally:
        for name in set(sys.modules) - before:
            if name.startswith("mmx_pkg") or name in {
                "folder_paths", "comfy", "comfy.utils",
            }:
                sys.modules.pop(name, None)


def _import_under_comfy_stubs():
    with _comfy_stubs():
        from mmx_pkg.director import context_identity, segment_loras
        from mmx_pkg.director.plan import SegmentPlan, parse_segment_loras

    return context_identity, segment_loras, SegmentPlan, parse_segment_loras


(
    context_identity,
    segment_loras,
    SegmentPlan,
    parse_segment_loras,
) = _import_under_comfy_stubs()


# --------------------------------------------------------------------------- #
# timeline parsing
# --------------------------------------------------------------------------- #
def test_a_segment_without_loras_declares_nothing():
    assert parse_segment_loras(None) == []
    assert parse_segment_loras({}) == []
    assert parse_segment_loras({"loras": []}) == []


def test_one_declared_lora_keeps_its_file_and_strength():
    seg = {"loras": [{"file": "MiniMax H3/style.safetensors", "strength": 0.75}]}
    assert parse_segment_loras(seg) == [("MiniMax H3/style.safetensors", 0.75)]


def test_several_loras_keep_their_declared_order():
    seg = {
        "loras": [
            {"file": "a.safetensors", "strength": 1.0},
            {"file": "b.safetensors", "strength": 0.5},
        ]
    }
    assert parse_segment_loras(seg) == [("a.safetensors", 1.0), ("b.safetensors", 0.5)]


def test_a_missing_strength_defaults_to_full_strength():
    assert parse_segment_loras({"loras": [{"file": "a.safetensors"}]}) == [
        ("a.safetensors", 1.0)
    ]


def test_malformed_stacks_are_ignored_entry_by_entry():
    assert parse_segment_loras({"loras": "a.safetensors"}) == []
    assert parse_segment_loras({"loras": [{"file": ""}, {}, 42, None, []]}) == []
    assert parse_segment_loras({"loras": [{"file": "a", "strength": "loud"}]}) == []
    # One unreadable entry must not throw away the readable ones.
    assert parse_segment_loras(
        {"loras": [{"file": "a.safetensors"}, {"strength": 1.0}]}
    ) == [("a.safetensors", 1.0)]


def test_a_plain_filename_entry_counts_as_full_strength():
    assert parse_segment_loras({"loras": ["a.safetensors"]}) == [("a.safetensors", 1.0)]


# --------------------------------------------------------------------------- #
# persistent cache identity
# --------------------------------------------------------------------------- #
def _segment(loras=None, **overrides):
    seg = SegmentPlan(
        index=0,
        start_frame=0,
        end_frame=16,
        prompt="a knight",
        task_type="t2v",
        task_key="t2v",
        use_global=False,
        loras=list(loras or []),
    )
    for key, value in overrides.items():
        setattr(seg, key, value)
    return seg


class _Plan:
    frame_rate = 24.0
    width = 768
    height = 1344
    ref_max_size = 768
    output_mode = "fixed"
    edit_mode = "global"
    spatial_stride = 32
    source_width = 0
    source_height = 0
    segments: list = []


def test_the_segment_identity_changes_when_the_stack_changes():
    plain = context_identity.segment_identity(_segment(), _Plan())
    loud = context_identity.segment_identity(
        _segment([("a.safetensors", 1.0)]), _Plan()
    )
    louder = context_identity.segment_identity(
        _segment([("a.safetensors", 0.5)]), _Plan()
    )
    assert plain != loud
    assert loud != louder


def test_a_segment_without_loras_adds_no_identity_key():
    # A project saved before the field existed must keep its cached Motion
    # Context: the fingerprint may only grow when a stack is actually declared.
    identity = context_identity.segment_identity(_segment(), _Plan())
    assert "loras" not in identity


def test_the_declared_stack_is_part_of_the_identity():
    identity = context_identity.segment_identity(
        _segment([("a.safetensors", 0.8), ("b.safetensors", 1.0)]), _Plan()
    )
    assert identity["loras"] == [["a.safetensors", 0.8], ["b.safetensors", 1.0]]


def test_the_first_pass_fingerprint_changes_when_the_stack_changes():
    plain_seg = _segment()
    loud_seg = _segment([("a.safetensors", 1.0)])
    plain_plan, loud_plan = _Plan(), _Plan()
    plain_plan.segments = [plain_seg]
    loud_plan.segments = [loud_seg]
    plain = context_identity.context_producer_fingerprint(plain_seg, plain_plan, {})
    loud = context_identity.context_producer_fingerprint(loud_seg, loud_plan, {})
    assert plain != loud


def test_a_segment_without_a_stack_keeps_its_producer_digest():
    # The digest a project saved before the field existed must still validate, so
    # declaring nothing may not move the fingerprint at all.
    seg = _segment()
    plan = _Plan()
    plan.segments = [seg]
    first = context_identity.context_producer_fingerprint(seg, plan, {})
    again = context_identity.context_producer_fingerprint(_segment(), plan, {})
    assert first == again


# --------------------------------------------------------------------------- #
# anchor chunks
# --------------------------------------------------------------------------- #
def test_an_anchor_chunk_renders_with_its_owner_stack():
    from mmx_pkg.director import anchor_ladder

    owner = _segment([("a.safetensors", 0.6)])
    plan = _Plan()
    plan.segments = [owner]
    plan.anchors = anchor_ladder.parse_anchor_config(
        {"anchors": {"mode": "soft"}}, plan.segments,
    )
    with _comfy_stubs():
        anchor = anchor_ladder.build_anchor_segment(plan, plan.anchors.item(0))
    assert anchor.loras == [("a.safetensors", 0.6)]


# --------------------------------------------------------------------------- #
# per-segment model
# --------------------------------------------------------------------------- #
class _FakeModel:
    """Stand-in for a ComfyUI ModelPatcher: clone copies, patches do not leak."""

    def __init__(self, patches=None):
        self.patches = list(patches or [])

    def clone(self):
        return _FakeModel(list(self.patches))


@pytest.fixture
def fake_lora_backend(monkeypatch):
    calls: list[tuple[str, float]] = []

    def _resolve(name):
        return f"/models/loras/{name}"

    def _load(path):
        return {"path": path}

    def _apply(model, weights, strength):
        calls.append((weights["path"], strength))
        model.patches.append((weights["path"], strength))
        return model

    monkeypatch.setattr(segment_loras, "_resolve_lora_path", _resolve)
    monkeypatch.setattr(segment_loras, "_load_lora_weights", _load)
    monkeypatch.setattr(segment_loras, "_apply_lora", _apply)
    return calls


def test_a_segment_without_a_stack_uses_the_shared_model_as_is(fake_lora_backend):
    shared = _FakeModel()
    assert segment_loras.apply_segment_loras(shared, []) is shared
    assert fake_lora_backend == []


def test_a_declared_stack_is_applied_to_a_private_clone(fake_lora_backend):
    shared = _FakeModel()
    seg_model = segment_loras.apply_segment_loras(
        shared, [("a.safetensors", 1.0), ("b.safetensors", 0.5)]
    )
    assert seg_model is not shared
    assert seg_model.patches == [
        ("/models/loras/a.safetensors", 1.0),
        ("/models/loras/b.safetensors", 0.5),
    ]
    # The shared model every other segment samples with is untouched.
    assert shared.patches == []


def test_a_missing_lora_file_fails_loudly(monkeypatch):
    monkeypatch.setattr(segment_loras, "_resolve_lora_path", lambda name: None)
    shared = _FakeModel()
    with pytest.raises(RuntimeError) as excinfo:
        segment_loras.apply_segment_loras(
            shared, [("ghost.safetensors", 1.0)], label="Segment 2"
        )
    assert "ghost.safetensors" in str(excinfo.value)
    assert "Segment 2" in str(excinfo.value)
    assert shared.patches == []


def test_the_loader_runs_once_per_segment_not_once_per_sample(monkeypatch):
    loaded: list[str] = []

    monkeypatch.setattr(segment_loras, "_resolve_lora_path", lambda name: f"/l/{name}")
    monkeypatch.setattr(
        segment_loras,
        "_load_lora_weights",
        lambda path: loaded.append(path) or {"path": path},
    )
    monkeypatch.setattr(
        segment_loras, "_apply_lora", lambda model, weights, strength: model
    )
    segment_loras.apply_segment_loras(_FakeModel(), [("a.safetensors", 1.0)])
    assert loaded == ["/l/a.safetensors"]
