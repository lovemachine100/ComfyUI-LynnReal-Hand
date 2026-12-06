"""LynnReal-Hand Fast for ComfyUI: hand-motion + camera controlled, first-frame anchored video (ComfyUI port; contains code derived from LynnReal-AI/LynnReal, see NOTICE)."""
from .nodes import LynnRealHandExtension


async def comfy_entrypoint() -> LynnRealHandExtension:
    return LynnRealHandExtension()
