"""LynnReal-Hand Fast transformer on top of ComfyUI's native MiniMax-H3 blocks.

The checkpoint (converted by the LynnRealHandConvertWeights node / converter.py) uses the same tensor names
as the native H3 checkpoints, plus
  * ``blocks.N.adaln_proj.table_{0..4}``  - the AdaLN modulation of the five fixed (t, r) rows of the Fast schedule
    (replaces the 13B parameters of the learned projections)
  * ``delta_embedding.proj_in/proj_out``   - the second time MLP of the flow-map conditioning (gate 0.25).
"""
from __future__ import annotations

import contextlib
import json
import logging

import torch
import torch.nn as nn

import comfy.ldm.minimax.model as packed

ANYFLOW_GATE = 0.25
# (t, r) rows per AdaLN table: 0 prefix [0.999, 1.0], 1 hand/commit [1.0], 2..4 the three noisy transitions
ADALN_ROWS = (2, 1, 1, 1, 1)
SCHEDULE_SIGMAS = (1.0, 6.0 / 7.0, 0.6, 0.0)


class TableAdaln(nn.Module):
    """Drop-in for ``AdalnProj`` of one block: returns the stored modulation of the active (t, r) row set."""

    def __init__(self, hidden, device=None):
        super().__init__()
        self.hidden = hidden
        for k, rows in enumerate(ADALN_ROWS):
            self.register_buffer(f"table_{k}", torch.empty(rows * 3, 6 * hidden, dtype=torch.bfloat16, device=device))
        self.state = None   # shared dict {"set": int}, assigned by the model

    def forward(self, t_emb):
        return getattr(self, f"table_{self.state['set']}").chunk(6, dim=-1)


@contextlib.contextmanager
def _tables_instead_of_projections():
    """DiTBlock builds a 96768 x 2688 AdalnProj eagerly; build tables for the blocks instead (final layer unchanged)."""
    original = packed.AdalnProj

    def factory(t_dim, hidden, expand, modalities, **kw):
        if expand == 6:
            return TableAdaln(hidden, device=kw.get("device"))
        return original(t_dim, hidden, expand, modalities, **kw)

    packed.AdalnProj = factory
    try:
        yield
    finally:
        packed.AdalnProj = original


class LynnRealHandModel(packed.MiniMaxH3ImageModel):
    """Audio-less H3 stack with table AdaLN and the (t, r) time conditioning.  Not used through ``forward``."""

    def __init__(self, anyflow_gate=ANYFLOW_GATE, **kwargs):
        kwargs.setdefault("pdd_sigmas", [1.0, 0.0])
        kwargs.pop("image_model", None)
        device = kwargs.get("device")
        operations = kwargs["operations"]
        with _tables_instead_of_projections():
            super().__init__(**kwargs)
        self._adaln_state = {"set": 0}
        for block in self.blocks:
            block.adaln_proj.state = self._adaln_state
        self.anyflow_gate = float(anyflow_gate)
        self.delta_embedding = packed.TimeEmbedder(
            kwargs.get("timestep_input_dim", 256), kwargs.get("time_embed_hidden_size", 5376),
            kwargs.get("time_embed_dim", 2688), dtype=torch.float32, device=device, operations=operations)

    # ---- state --------------------------------------------------------------------------------------
    def ensure_buffers(self, device):
        """Tables and rope frequencies are plain buffers (not comfy-ops weights); keep them on the compute device."""
        for block in self.blocks:
            block.adaln_proj.to(device)
        self.rope.to(device)

    def set_adaln(self, index: int):
        self._adaln_state["set"] = int(index)

    def forward(self, *a, **k):  # pragma: no cover
        raise RuntimeError("LynnRealHandModel is driven by engine.generate(), not by a sampler")

    # ---- embeddings ---------------------------------------------------------------------------------
    def embed_video(self, rows, dtype):
        """rows [N,96] fp32 -> [N, hidden] (video_patch_proj is an fp32 island)."""
        return self.video_patch_proj(rows.to(torch.float32)).to(dtype)

    def embed_text(self, text, dtype):
        """text [L,5120] -> refined [L, hidden]."""
        return self.token_refiner(self.condition_proj(text.to(dtype)))

    def embed_prefix(self, text, anchor_rows, dtype):
        return torch.cat((self.embed_text(text, dtype), self.embed_video(anchor_rows, dtype)), dim=0)

    def time_embedding(self, t, r):
        """t, r: 0-dim fp32 -> [1, time_embed_dim] fp32 = (1-g) * te(t) + g * de(r)."""
        te = self.time_embedder(t.reshape(1).to(torch.float32))
        de = self.delta_embedding(r.reshape(1).to(torch.float32))
        return (1.0 - self.anyflow_gate) * te + self.anyflow_gate * de

    def final_head(self, h, t, r):
        """Output head of a noisy step: raw video velocity rows [N, 96] fp32 (data-ward convention, not negated)."""
        fl = self.final_layer
        temb = self.time_embedding(t, r)
        # silu runs in fp32 and only the result is rounded to the projection dtype (as in the reference)
        proj = fl.adaln_proj.linear
        mod = proj(torch.nn.functional.silu(temb).to(h.dtype))
        shift, scale = mod.view(1, -1).chunk(2, dim=-1)
        x = (fl.norm(h) * (1.0 + scale.to(h.dtype)) + shift.to(h.dtype)).to(torch.float32)
        return fl.video_out(x)


# ---------------------------------------------------------------------------------------------- loading
UNET_CONFIG = dict(
    image_model="minimax_h3_image", num_layers=50, token_refiner_num_layers=2, hidden_size=5376,
    latents_dim=24, attention_head_dim=128, num_attention_heads=56, ffn_hidden_size=14336, text_dim=5120,
    pdd_sigmas=[1.0, 0.0],
)


def unet_config_from_state_dict(sd):
    cfg = dict(UNET_CONFIG)
    n = 0
    while f"blocks.{n}.attn.qkv_proj.weight" in sd:
        n += 1
    cfg["num_layers"] = n
    cfg["hidden_size"] = sd["video_patch_proj.weight"].shape[0]
    cfg["attention_head_dim"] = sd["blocks.0.attn.q_norm.weight"].shape[0]
    cfg["num_attention_heads"] = sd["blocks.0.attn.qkv_proj.weight"].shape[0] // (3 * cfg["attention_head_dim"])
    cfg["ffn_hidden_size"] = sd["blocks.0.mlp.fc1.weight"].shape[0] // 2
    cfg["text_dim"] = sd["condition_proj.weight"].shape[1]
    cfg["time_embed_hidden_size"] = sd["time_embedder.proj_in.weight"].shape[0]
    cfg["time_embed_dim"] = sd["time_embedder.proj_out.weight"].shape[0]
    cfg["timestep_input_dim"] = sd["time_embedder.proj_in.weight"].shape[1]
    cfg["rope_inv_freq_len"] = sd["rope.inv_freq"].shape[0]
    t = 0
    while f"token_refiner.blocks.{t}.attn.qkv_proj.weight" in sd:
        t += 1
    cfg["token_refiner_num_layers"] = t
    return cfg


def load_hand_model(path: str, disable_dynamic: bool = False):
    """Load a converted Fast checkpoint into a ModelPatcher (dynamic VRAM aware, quantised linears supported)."""
    import comfy.model_base
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.storage
    import comfy.supported_models
    import comfy.utils

    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    for need in ("blocks.0.adaln_proj.table_0", "delta_embedding.proj_in.weight", "video_patch_proj.weight"):
        if need not in sd:
            raise RuntimeError(f"[LynnRealHandLoader] {path} is not a converted LynnReal-Hand Fast checkpoint "
                               f"(missing {need}); run the LynnRealHandConvertWeights node")
    meta = json.loads((metadata or {}).get("lynnreal_hand", "{}") or "{}")
    if meta.get("adaln_rows") and tuple(meta["adaln_rows"]) != ADALN_ROWS:
        raise RuntimeError(f"[LynnRealHandLoader] unsupported AdaLN schedule {meta['adaln_rows']}")
    sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)
    parameters = comfy.utils.calculate_parameters(sd)
    weight_dtype = comfy.utils.weight_dtype(sd)
    load_device = mm.get_torch_device()
    offload_device = mm.unet_offload_device()

    unet_config = unet_config_from_state_dict(sd)
    model_config = comfy.supported_models.MiniMaxH3Image(unet_config)
    quant_config = comfy.utils.detect_layer_quantization(sd, "")
    if quant_config:
        model_config.quant_config = quant_config
    supported = list(model_config.supported_inference_dtypes)
    if model_config.quant_config is not None:
        weight_dtype = None
    unet_dtype = mm.unet_dtype(model_params=parameters, supported_dtypes=supported, weight_dtype=weight_dtype)
    if model_config.quant_config is not None:
        manual_cast = mm.unet_manual_cast(None, load_device, supported)
    else:
        manual_cast = mm.unet_manual_cast(unet_dtype, load_device, supported)
    model_config.set_inference_dtype(unet_dtype, manual_cast, device=load_device)

    class LynnRealHandBase(comfy.model_base.BaseModel):
        def __init__(self, cfg, device=None):
            super().__init__(cfg, model_type=comfy.model_base.ModelType.FLOW, device=device,
                             unet_model=LynnRealHandModel)

    model = LynnRealHandBase(model_config)
    ModelPatcher = comfy.model_patcher.ModelPatcher if disable_dynamic else comfy.model_patcher.CoreModelPatcher
    patcher = ModelPatcher(model, load_device=load_device, offload_device=offload_device,
                           fast_disk=comfy.storage.state_dict_fast_disk(sd))
    if not mm.is_device_cpu(offload_device):
        model.to(offload_device)
    model.load_model_weights(sd, "", assign=patcher.is_dynamic())
    if len(sd) > 0:
        logging.info("[LynnRealHand] left over keys: %s", list(sd.keys())[:8])
    patcher.cached_patcher_init = (load_hand_model, (path, disable_dynamic))
    return patcher
