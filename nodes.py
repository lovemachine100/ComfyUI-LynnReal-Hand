"""ComfyUI nodes of LynnReal-Hand Fast (hand + camera controlled, first-frame anchored video, 960x540).

All media handling (hand video, camera file, decode) happens inside nodes; weights are loaded from disk by the loader
nodes.  Heavy imports are done inside the node functions.
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import torch
from typing_extensions import override

import folder_paths
from comfy_api.latest import ComfyExtension, io

HandModel = io.Custom("LYNNREAL_HAND_MODEL")
HandEncoderT = io.Custom("LYNNREAL_HAND_ENCODER")
HandDecoderT = io.Custom("LYNNREAL_HAND_DECODER")
HandCond = io.Custom("LYNNREAL_HAND_COND")
HandLatent = io.Custom("LYNNREAL_HAND_LATENT")
HandCamera = io.Custom("LYNNREAL_HAND_CAMERA")

# Released weights (HF layout: transformer/, hand_encoder/, decoder/) live in models/lynnreal_hand/<name>/ ;
# extra_model_paths.yaml may add more roots with a `lynnreal_hand:` entry.
FOLDER = "lynnreal_hand"
folder_paths.add_model_folder_path(FOLDER, os.path.join(folder_paths.models_dir, FOLDER))
DEFAULT_CONVERTED_NAME = "lynnreal_hand_fast_bf16.safetensors"
CANVAS_W, CANVAS_H = 960, 544                       # generation canvas; two rows are cropped on decode
NATIVE_FRAMES = {124: 37, 158: 47, 243: 72, 260: 77}
KV_BYTES_PER_TOKEN_LAYER = 7168 * 2 * 2             # K + V, bf16


def _err(node, msg):
    return RuntimeError(f"[{node}] {msg}")


def _resolve_weights_dir(node, weights_dir, marker):
    """Absolute path -> as is.  Relative / empty -> searched in every registered `lynnreal_hand` root (the root itself
    when empty, or a sub-folder holding `marker`)."""
    w = (weights_dir or "").strip().strip('"')
    if os.path.isabs(w):
        return w
    roots = folder_paths.get_folder_paths(FOLDER)
    cands = []
    for r in roots:
        cands.append(os.path.join(r, w) if w else r)
        if not w and os.path.isdir(r):
            cands += [os.path.join(r, d) for d in sorted(os.listdir(r))]
    for c in cands:
        if os.path.isfile(os.path.join(c, marker)):
            return c
    raise _err(node, f"LynnReal-Hand-Fast-preview folder not found (looked for {marker} in {cands or roots}); "
                     f"download it to ComfyUI/models/{FOLDER}/<name>/")


def _converted_out_dir():
    """Where the convert node writes: the first registered `diffusion_models` root that is really named
    `diffusion_models` (ComfyUI registers the legacy `models/unet` first), else the first root."""
    roots = folder_paths.get_folder_paths("diffusion_models")
    for r in roots:
        if os.path.basename(os.path.normpath(r)).lower() == "diffusion_models":
            return r
    return roots[0]


# ------------------------------------------------------------------------------------------------ loaders
class LynnRealHandLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LynnRealHandLoader",
            display_name="LynnReal-Hand Fast Loader",
            category="LynnReal-Hand",
            description="Loads a converted LynnReal-Hand Fast transformer (made by LynnRealHandConvertWeights) from "
                        "diffusion_models. BF16 streams through ComfyUI's dynamic VRAM; int8 files use the native INT8 ops.",
            inputs=[io.Combo.Input("model_name", options=folder_paths.get_filename_list("diffusion_models"))],
            outputs=[HandModel.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model_name):
        from .model import load_hand_model
        path = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        return io.NodeOutput(load_hand_model(path))


class LynnRealHandAuxLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LynnRealHandAuxLoader",
            display_name="LynnReal-Hand Encoder/Decoder Loader",
            category="LynnReal-Hand",
            description="Loads the compact hand encoder (hand_encoder/encoder.safetensors) and the Ultra-Fast-VAE "
                        "decoder (decoder/weights.safetensors) from a LynnReal-Hand-Fast-preview directory "
                        "(under models/lynnreal_hand/; empty = auto-detect, or an absolute path).",
            inputs=[io.String.Input("weights_dir", default="")],
            outputs=[HandEncoderT.Output(display_name="hand_encoder"), HandDecoderT.Output(display_name="decoder")],
        )

    @classmethod
    def execute(cls, weights_dir):
        from .aux_models import HandEncoder, UltraFastDecoder
        weights_dir = _resolve_weights_dir("LynnRealHandAuxLoader", weights_dir, "hand_encoder/encoder.safetensors")
        enc = os.path.join(weights_dir, "hand_encoder", "encoder.safetensors")
        dec = os.path.join(weights_dir, "decoder", "weights.safetensors")
        for p in (enc, dec):
            if not os.path.isfile(p):
                raise _err("LynnRealHandAuxLoader", f"missing {p}")
        return io.NodeOutput(HandEncoder(enc), UltraFastDecoder(dec))


class LynnRealHandConvertWeights(io.ComfyNode):
    """Separate node (not an auto-convert inside the loader): the loader's file list is built before the workflow runs,
    so a file that appears mid-run could not be selected; one explicit conversion is also easy to see and delete."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LynnRealHandConvertWeights",
            display_name="LynnReal-Hand Convert Weights (run once)",
            category="LynnReal-Hand",
            description="Converts the downloaded LynnReal-Hand-Fast-preview transformer (transformer/ shards, HF layout) "
                        "into one ComfyUI-layout file in models/diffusion_models. Does nothing if the output already "
                        "exists. File operation only (writes about 30-40 GB); afterwards the shards can be deleted and "
                        "the loader list refreshed (press R).",
            inputs=[io.String.Input("shard_dir", default="", tooltip="folder holding transformer/ ; relative to models/lynnreal_hand, empty = auto-detect, or absolute"),
                    io.String.Input("output_name", default=DEFAULT_CONVERTED_NAME)],
            outputs=[io.String.Output(display_name="model_name")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, shard_dir, output_name):
        import comfy.model_management
        import comfy.utils
        name = os.path.basename(output_name.strip()) or DEFAULT_CONVERTED_NAME
        if not name.endswith(".safetensors"):
            name += ".safetensors"
        out_dir = _converted_out_dir()
        out = os.path.join(out_dir, name)
        existing = folder_paths.get_full_path("diffusion_models", name)     # any registered diffusion_models root
        if existing is not None:
            print(f"[LynnReal-Hand] {existing} already exists, nothing to do", flush=True)
            return io.NodeOutput(name)
        src = _resolve_weights_dir("LynnRealHandConvertWeights", shard_dir,
                                   "transformer/diffusion_pytorch_model.safetensors.index.json")
        from .converter import convert
        total = convert(src, out, dry_run=True)                     # plan only: validates the layout, returns bytes
        os.makedirs(out_dir, exist_ok=True)
        free = shutil.disk_usage(out_dir).free
        if free < total * 1.05:
            raise _err("LynnRealHandConvertWeights", f"need {total / 1e9:.1f} GB free in {out_dir}, have {free / 1e9:.1f} GB")
        bar = None

        def progress(i, n):
            nonlocal bar
            comfy.model_management.throw_exception_if_processing_interrupted()
            if bar is None:
                bar = comfy.utils.ProgressBar(n)
            bar.update_absolute(i, n)
        convert(src, out, progress=progress)
        return io.NodeOutput(name)


# ------------------------------------------------------------------------------------------------ conditioning
class LynnRealHandConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LynnRealHandConditioning",
            display_name="LynnReal-Hand Conditioning (text + first frame)",
            category="LynnReal-Hand",
            description="Qwen3-VL presentation '<Picture 1>: <image> caption' (hidden state 50, tags) and the H3-VAE "
                        "anchor latent of the first frame, on the 960x544 canvas.",
            inputs=[io.Clip.Input("clip"), io.Vae.Input("vae"), io.Image.Input("image"),
                    io.String.Input("caption", multiline=True)],
            outputs=[HandCond.Output(display_name="cond")],
        )

    @classmethod
    def execute(cls, clip, vae, image, caption):
        import comfy.utils
        img = image[:1, ..., :3]
        samples = comfy.utils.common_upscale(img.movedim(-1, 1), CANVAS_W, CANVAS_H, "lanczos", "center")
        img = samples.movedim(1, -1)
        tokens = clip.tokenize(caption, images=[img])
        cond = clip.encode_from_tokens_scheduled(tokens)
        emb, extra = cond[0][0], cond[0][1]
        tags = extra.get("minimax_token_tags")
        if tags is None:
            raise _err("LynnRealHandConditioning", "the text encoder returned no minimax_token_tags "
                                                  "(load a Qwen3-VL-32B H3 encoder with CLIPLoader type=minimax)")
        anchor = vae.encode(img)
        if anchor.ndim == 5:
            anchor = anchor[0]
        if tuple(anchor.shape) != (24, 1, CANVAS_H // 16, CANVAS_W // 16):
            raise _err("LynnRealHandConditioning", f"anchor latent has shape {tuple(anchor.shape)}, "
                                                  f"expected (24, 1, {CANVAS_H // 16}, {CANVAS_W // 16}); use the H3 video VAE")
        return io.NodeOutput({"text": emb[0].detach().to("cpu"), "tags": tags.detach().to("cpu").long(),
                              "anchor": anchor.detach().to("cpu", torch.float32)})


class LynnRealHandEncode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LynnRealHandEncode",
            display_name="LynnReal-Hand Encode Hand Video",
            category="LynnReal-Hand",
            description="Hand-motion video (124/158/243/260 frames) -> hand latents with the compact taeh3 encoder, "
                        "cover-cropped to 16:9 and scaled to 960x544.",
            inputs=[io.Image.Input("hand_video"), HandEncoderT.Input("hand_encoder")],
            outputs=[HandLatent.Output(display_name="hand_latents")],
        )

    @classmethod
    def execute(cls, hand_video, hand_encoder):
        import comfy.model_management as mm
        import comfy.utils
        frames = hand_video.shape[0]
        if frames not in NATIVE_FRAMES:
            raise _err("LynnRealHandEncode", f"hand video has {frames} frames; supported spans are {list(NATIVE_FRAMES)}")
        x = comfy.utils.common_upscale(hand_video[..., :3].movedim(-1, 1), CANVAS_W, CANVAS_H, "lanczos", "center")
        x = x.movedim(1, -1).clamp(0, 1)
        # the reference stores the cache as bf16 per 17-frame piece
        device = mm.get_torch_device()
        hand_encoder.to(device)
        try:
            lat = hand_encoder.encode(x).to(torch.bfloat16)
        finally:
            hand_encoder.to("cpu")
            mm.soft_empty_cache()
        if lat.shape[1] != NATIVE_FRAMES[frames]:
            raise _err("LynnRealHandEncode", f"got {lat.shape[1]} latent frames, expected {NATIVE_FRAMES[frames]}")
        return io.NodeOutput({"latents": lat.cpu(), "frames": frames})


def _first_frame_relative_w2c(c2w):
    inv = np.linalg.inv(c2w)
    rel = inv @ c2w[:1]
    rel[0] = np.eye(4, dtype=rel.dtype)
    return rel


def _latent_pixel_indices(frames):
    offsets = np.array([0, 1, 5, 9, 13])
    out = []
    for base in range(0, frames, 17):
        p = base + offsets
        out.append(p[p < frames])
    return np.concatenate(out)


class LynnRealHandCamera(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LynnRealHandCamera",
            display_name="LynnReal-Hand Camera",
            category="LynnReal-Hand",
            description="Latent-aligned camera: a runtime camera.npz (camera_viewmats [L,4,4]) or a raw absolute c2w "
                        "trajectory (camera_c2w / pose [frames,4,4], converted to first-frame-relative w2c), or a static camera.",
            inputs=[io.Combo.Input("mode", options=["npz", "static"]),
                    io.String.Input("camera_npz", default="", tooltip="Path of the .npz (absolute, or relative to the ComfyUI input folder)."),
                    io.Int.Input("frames", default=124, min=5, max=260, tooltip="RGB frames of the hand video; selects the latent count.")],
            outputs=[HandCamera.Output(display_name="camera")],
        )

    @classmethod
    def execute(cls, mode, camera_npz, frames):
        if frames not in NATIVE_FRAMES:
            raise _err("LynnRealHandCamera", f"frames must be one of {list(NATIVE_FRAMES)}")
        length = NATIVE_FRAMES[frames]
        if mode == "static":
            views = np.repeat(np.eye(4, dtype=np.float32)[None], length, axis=0)
        else:
            path = camera_npz if os.path.isabs(camera_npz) else os.path.join(folder_paths.get_input_directory(), camera_npz)
            if not os.path.isfile(path):
                raise _err("LynnRealHandCamera", f"camera file not found: {path}")
            data = np.load(path, allow_pickle=False)
            if "camera_viewmats" in data:
                views = data["camera_viewmats"].astype(np.float32)
            else:
                key = "camera_c2w" if "camera_c2w" in data else ("pose" if "pose" in data else None)
                if key is None:
                    raise _err("LynnRealHandCamera", "npz needs camera_viewmats, camera_c2w or pose")
                c2w = data[key].astype(np.float64)
                if c2w.shape != (frames, 4, 4):
                    raise _err("LynnRealHandCamera", f"{key} must be [{frames},4,4], got {c2w.shape}")
                views = _first_frame_relative_w2c(c2w)[_latent_pixel_indices(frames)].astype(np.float32)
        if views.shape != (length, 4, 4) or not np.isfinite(views).all():
            raise _err("LynnRealHandCamera", f"camera must be finite [{length},4,4], got {views.shape}")
        return io.NodeOutput({"viewmats": torch.from_numpy(views), "frames": frames})


# ------------------------------------------------------------------------------------------------ sampler
class LynnRealHandFastSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LynnRealHandFastSampler",
            display_name="LynnReal-Hand Fast Sampler",
            category="LynnReal-Hand",
            description="Causal W2 rollout: prefix, then per 5-latent chunk hand prefill, 3 flow-map steps and history commit. "
                        "Steps (3), shift and window (2) are fixed by the checkpoint's AdaLN tables. Seed 42 reproduces the "
                        "reference noise order.",
            inputs=[HandModel.Input("model"), HandCond.Input("cond"), HandLatent.Input("hand_latents"),
                    HandCamera.Input("camera"),
                    io.Int.Input("seed", default=42, min=0, max=0xffffffffffffffff),
                    io.Int.Input("max_chunks", default=0, min=0, max=16, tooltip="0 = all chunks (17 frames each); 1 = first 17 frames."),
                    io.Combo.Input("kv_cache", options=["gpu", "cpu"], default="gpu",
                                   tooltip="Where the per-layer K/V history lives. cpu saves ~9 GB VRAM at ~0.4 s per forward."),
                    io.Boolean.Input("prefetch_blocks", default=False,
                                     tooltip="Experimental: ComfyUI's dynamic-VRAM block prefetch queue.")],
            outputs=[io.Latent.Output(display_name="latent")],
        )

    @classmethod
    def execute(cls, model, cond, hand_latents, camera, seed, max_chunks, kv_cache, prefetch_blocks):
        import comfy.model_management as mm
        import comfy.utils
        from . import engine
        lat = hand_latents["latents"]
        views = camera["viewmats"]
        if views.shape[0] != lat.shape[1]:
            raise _err("LynnRealHandFastSampler", f"camera has {views.shape[0]} latent frames, hand condition {lat.shape[1]}")
        text_len = cond["text"].shape[0]
        kv_tokens = text_len + 510 * 16
        kv_need = 0 if kv_cache == "cpu" else int(kv_tokens * KV_BYTES_PER_TOKEN_LAYER * 50 * 0.75)
        mm.load_models_gpu([model], memory_required=kv_need + 3 * 1024 ** 3)
        net = model.model.diffusion_model
        device = mm.get_torch_device()
        dtype = model.model.manual_cast_dtype or model.model.get_dtype()
        total = (lat.shape[1] + 4) // 5
        chunks = min(total, max_chunks) if max_chunks else total
        pbar = comfy.utils.ProgressBar(chunks)

        def progress(done, _count):
            pbar.update_absolute(done, chunks)
            mm.throw_exception_if_processing_interrupted()

        prefetch = None
        if prefetch_blocks:
            import comfy.model_prefetch as mp
            queue = mp.make_prefetch_queue(list(net.blocks), device, {"prefetch_dynamic_vbars": True})
            if queue is not None:
                def prefetch(i, block, _q=queue):
                    mp.prefetch_queue_pop(_q, device, block)
        out = engine.generate(
            net, cond["text"], cond["tags"], cond["anchor"], lat, views, seed=seed, max_chunks=max_chunks or None,
            device=device, dtype=dtype, kv_device=(torch.device("cpu") if kv_cache == "cpu" else device),
            prefetch=prefetch, progress=progress)
        mm.soft_empty_cache()
        return io.NodeOutput({"samples": out.to(mm.intermediate_device()), "lynnreal_hand": True})


class LynnRealHandDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LynnRealHandDecode",
            display_name="LynnReal-Hand Decode (Ultra-Fast-VAE)",
            category="LynnReal-Hand",
            description="Decodes the rollout latents chunk by chunk (5 latents -> 17 frames, 2-latent tail -> 5) to 960x540.",
            inputs=[io.Latent.Input("latent"), HandDecoderT.Input("decoder")],
            outputs=[io.Image.Output(display_name="frames")],
        )

    @classmethod
    def execute(cls, latent, decoder):
        import comfy.model_management as mm
        z = latent["samples"]
        if z.ndim != 5 or z.shape[1] != 24:
            raise _err("LynnRealHandDecode", f"expected [1,24,T,34,60] latents, got {tuple(z.shape)}")
        device = mm.get_torch_device()
        decoder.to(device, torch.float16 if mm.is_device_cuda(device) else torch.float32)
        frames = []
        try:
            for start in range(0, z.shape[2], 5):
                frames.append(decoder.decode(z[:, :, start:start + 5]).to(mm.intermediate_device()))
        finally:
            decoder.to("cpu", torch.float32)
            mm.soft_empty_cache()
        return io.NodeOutput(torch.cat(frames, dim=0))


class LynnRealHandExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [LynnRealHandLoader, LynnRealHandConvertWeights, LynnRealHandAuxLoader, LynnRealHandConditioning, LynnRealHandEncode,
                LynnRealHandCamera, LynnRealHandFastSampler, LynnRealHandDecode]
