"""BDD: a persisted AV-latent handoff payload must stay readable under a torch that guards loads.

Given a payload that contains a comfy NestedTensor, which is what the Motion Context handoff
      cache persists,
when  the pack's allowlist has been installed, which is what the node does before reading,
then  torch.load with weights_only=True returns the payload instead of raising
      "Unsupported global: GLOBAL comfy.nested_tensor.NestedTensor".

Before the fix the read failed on every segment: the cache was written and never reused, so a
segment asked to continue from its predecessor rendered from its prompt alone.

The allowlist API only exists from a certain torch on; older builds default `weights_only` to
False and never hit this, so the case is skipped there rather than faked.
"""
import importlib.util
import pathlib

import pytest
import torch

from comfy.nested_tensor import NestedTensor

HELPER = pathlib.Path(__file__).resolve().parents[1] / "director" / "torch_safe_globals.py"

needs_allowlist_api = pytest.mark.skipif(
    not hasattr(torch.serialization, "add_safe_globals"),
    reason="this torch has no safe-globals allowlist and does not guard weights_only loads",
)


def _load_helper():
    spec = importlib.util.spec_from_file_location("h3_torch_safe_globals", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_allowlist_api
def test_the_handoff_cache_allowlists_the_nested_tensor(tmp_path):
    path = tmp_path / "payload.pt"
    torch.save({"stream": NestedTensor([torch.zeros(1, 2)])}, path)

    assert _load_helper().install() is True

    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert isinstance(loaded["stream"], NestedTensor)
    assert torch.equal(loaded["stream"].tensors[0], torch.zeros(1, 2))

