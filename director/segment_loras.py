"""Per-segment LoRA stacks.

The Director timeline lets one segment declare its own LoRA stack, so a single
project can put a style on the opening shot and leave the rest of the timeline on
the model that arrives from the graph. The stack is applied to a *clone* of the
shared model, because ``model`` is the same object every segment samples with and
patching it in place would leak this segment's LoRAs into all the others.

Loading reuses ComfyUI's own LoRA path (``comfy.utils.load_torch_file`` +
``comfy.sd.load_lora_for_models``) and its ``loras`` folder resolution, so a
safetensors file the ComfyUI LoRA node can see is a file this can see.
"""

from __future__ import annotations

import logging

log = logging.getLogger("ComfyUI-MiniMax-H3-Motion-Director.segment_loras")


def _resolve_lora_path(name: str) -> str | None:
    """Absolute path of a LoRA in ComfyUI's ``loras`` folders, or None."""
    import folder_paths

    try:
        return folder_paths.get_full_path("loras", name)
    except Exception:  # noqa: BLE001 - an unknown folder layout must not crash a render
        log.warning("Could not resolve LoRA folder for %r", name)
        return None


def _load_lora_weights(path: str):
    """Load one LoRA's state dict with ComfyUI's own torch loader."""
    import comfy.utils

    return comfy.utils.load_torch_file(path, safe_load=True)


def _apply_lora(model, weights, strength: float):
    """Patch one LoRA onto ``model`` (model side only) and return the result."""
    import comfy.sd

    patched, _clip = comfy.sd.load_lora_for_models(
        model, None, weights, float(strength), 0.0,
    )
    return patched


def apply_segment_loras(model, loras, *, label: str = ""):
    """Return the model this segment must sample with.

    With no declared stack the shared model is returned untouched, which is the
    pre-existing behaviour for every project saved before the field existed. With
    a stack, a clone is patched and returned; the shared model is never mutated.
    """
    entries = [
        (str(name), float(strength))
        for name, strength in (loras or [])
        if str(name or "").strip()
    ]
    if not entries:
        return model

    seg_model = model.clone()
    where = f" {label}" if label else ""
    for name, strength in entries:
        if float(strength) == 0.0:
            # ComfyUI's own LoRA node returns the model unchanged at strength 0;
            # keep that so a stack row used as a toggle behaves the same here.
            continue
        path = _resolve_lora_path(name)
        if not path:
            raise RuntimeError(
                "MiniMax H3 Motion Director: LoRA%s asks for %r, which is not in "
                "ComfyUI's loras folders. Install the file or clear that row from "
                "this segment's LoRA stack." % (where, name)
            )
        log.info(
            "Segment LoRA%s: applying %s at strength %g", where, name, float(strength),
        )
        seg_model = _apply_lora(seg_model, _load_lora_weights(path), float(strength))
    return seg_model


__all__ = ["apply_segment_loras"]
