"""The optional ``refmods`` input: RefMod pictures must reach the text encoder.

``refmod_conditioning`` only contributes latent reference blocks, so the text encoder
never sees the mod and a style LoRA can lose against it. With ``refmods`` connected the
segment conditioning is built by ``H3RefModsToVideo`` (ComfyUI-H3RefModPicker), which
encodes the prompt together with the mod pictures.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mmx_pkg.nodes import conditioning as cond


class _Mod:
    def __init__(self, name="alice"):
        self.name = name
        self.strengths = []

    def ref_block(self, strength):
        self.strengths.append(strength)
        return {"kind": "video", "name": self.name, "latent_t": 4}


class _PickerNode:
    calls: list[dict] = []

    @classmethod
    def execute(cls, **kwargs):
        cls.calls.append(kwargs)
        return SimpleNamespace(args=([["tex", {"minimax_refs": [{"refmod": True}]}]], "latent", "map"))


class _OfficialNode:
    calls: list[dict] = []

    @classmethod
    def execute(cls, **kwargs):
        cls.calls.append(kwargs)
        return SimpleNamespace(args=([["plain", {}]], "official_latent"))


@pytest.fixture(autouse=True)
def nodes_stubbed(monkeypatch):
    _PickerNode.calls, _OfficialNode.calls = [], []
    monkeypatch.setattr(cond, "_load_minimax_nodes", lambda: (_OfficialNode, _OfficialNode))
    monkeypatch.setattr(cond, "_load_refmod_node", lambda: _PickerNode)


def _run(**overrides):
    kwargs = dict(
        clip="clip", vae="vae", audio_vae="audio_vae", prompt="a prompt",
        width=576, height=1024, length=124, task_key="r2v",
    )
    kwargs.update(overrides)
    return cond.run_minimax_conditioning(**kwargs)


def test_refmods_build_the_conditioning_with_the_pack_node(caplog):
    caplog.set_level("INFO")
    mods = [(_Mod(), 1.0)]

    positive, negative, latent, _hint = _run(refmods=mods)

    assert (positive[0][0], negative, latent) == ("tex", [], "latent")
    assert _OfficialNode.calls == []
    assert "segment encoded with the mod pictures" in caplog.text
    call = _PickerNode.calls[0]
    assert call["mods"] is mods
    assert call["references"] == []
    assert (call["clip"], call["prompt"], call["video_vae"], call["audio_vae"]) == (
        "clip", "a prompt", "vae", "audio_vae")
    assert (call["width"], call["height"], call["length"], call["ref_image_size"]) == (576, 1024, 124, "match")


def test_segment_references_are_passed_to_the_pack_node_in_order():
    video = torch.zeros((5, 64, 64, 3))

    _run(
        refmods=[(_Mod(), 1.0)],
        ref_images={"ref_image_0": "img0", "ref_image_1": "img1"},
        ref_videos={"ref_video_0": video},
        ref_video_audios={"ref_video_audio_0": "track0"},
        ref_audios={"ref_audio_0": "voice0"},
    )

    references = _PickerNode.calls[0]["references"]
    assert references[2].pop("data") is video
    assert references == [
        {"kind": "image", "data": "img0", "name": "ref_image_0"},
        {"kind": "image", "data": "img1", "name": "ref_image_1"},
        {"kind": "video", "name": "ref_video_0", "audio": "track0"},
        {"kind": "audio", "data": "voice0", "name": "ref_audio_0"},
    ]


@pytest.mark.parametrize("refmods", [None, []])
def test_without_refmods_the_official_node_runs_as_before(refmods):
    positive, _neg, latent, _hint = _run(refmods=refmods)

    assert (positive[0][0], latent) == ("plain", "official_latent")
    assert _PickerNode.calls == []


@pytest.mark.parametrize("anchor", ["first_frame", "last_frame"])
def test_refmods_reject_keyframe_segments(anchor):
    with pytest.raises(ValueError, match="refmods"):
        _run(refmods=[(_Mod(), 1.0)], task_key="i2v", **{anchor: "frame"})
    assert _PickerNode.calls == []


def test_missing_pack_is_reported(monkeypatch):
    import sys

    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace(NODE_CLASS_MAPPINGS={}))
    with pytest.raises(RuntimeError, match="ComfyUI-H3RefModPicker"):
        cond._load_refmod_node()


def test_prepare_refmods_reports_blocks_and_a_distinct_cache_identity():
    mod = _Mod()

    blocks, identity = cond.prepare_refmods([(mod, 1.0), (_Mod("off"), 0.0), (None, 1.0)], None)

    assert [block["name"] for block in blocks] == ["alice"]
    assert mod.strengths == [1.0]
    assert identity == "encoded-" + cond.refmod_digest(blocks)


def test_prepare_refmods_accepts_a_single_mod_and_nothing():
    blocks, _identity = cond.prepare_refmods(_Mod(), None)

    assert len(blocks) == 1
    assert cond.prepare_refmods(None, None) == ([], "")


def test_both_refmod_inputs_are_refused():
    with pytest.raises(ValueError, match="only one"):
        cond.prepare_refmods([(_Mod(), 1.0)], [["tex", {}]])


def test_a_segment_can_switch_refmods_off():
    mods = [(_Mod(), 1.0)]

    assert cond.refmods_for_segment(mods, SimpleNamespace(refmod_enabled=True)) is mods
    assert cond.refmods_for_segment(mods, SimpleNamespace()) is mods
    assert cond.refmods_for_segment(mods, SimpleNamespace(refmod_enabled=False)) is None


def test_the_registered_director_binds_refmods():
    import inspect

    from mmx_pkg.nodes.director_inputs import MiniMaxH3MotionDirector

    assert "refmods" in inspect.signature(MiniMaxH3MotionDirector.execute).parameters
    assert "refmods" in MiniMaxH3MotionDirector.INPUT_TYPES()["optional"]
