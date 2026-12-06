# ComfyUI-LynnReal-Hand

LynnReal-Hand **Fast-preview** (hand-motion + camera controlled, first-frame anchored video, 960x540) as native-style
ComfyUI nodes, built on ComfyUI's MiniMax-H3 blocks. No file of the official repo is copied as a file, but the code was
written after reading it and parts (tile split / blend / thin decoder in `aux_models.py`, KV eviction / sigma schedule /
chunk loop in `engine.py`) follow the official code closely: it is **not a clean-room implementation** and is treated
as a derivative of LynnReal-AI/LynnReal under the MiniMax H3 Community License. No pip install is needed (torch,
safetensors, numpy only). Upstream: https://github.com/LynnReal-AI/LynnReal

## Install

1. `git clone https://github.com/lovemachine100/ComfyUI-LynnReal-Hand` into `ComfyUI/custom_nodes/` and restart ComfyUI.
2. Download `LynnReal-Hand-Fast-preview` (Hugging Face, user `shaohao011`, about 41 GB) with its folder layout
   (`transformer/`, `hand_encoder/`, `decoder/`) to `ComfyUI/models/lynnreal_hand/LynnReal-Hand-Fast-preview/`.
   Another location works if you add `lynnreal_hand: <path>` to `extra_model_paths.yaml`. For example, from the
   `ComfyUI_windows_portable` folder:

   ```
   python_embeded\python.exe -m pip install -U huggingface_hub
   python_embeded\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('shaohao011/LynnReal-Hand-Fast-preview', allow_patterns=['transformer/*', 'hand_encoder/*', 'decoder/*'], local_dir=r'ComfyUI\models\lynnreal_hand\LynnReal-Hand-Fast-preview')"
   ```

   or, with the Hugging Face CLI: `hf download shaohao011/LynnReal-Hand-Fast-preview --include "transformer/*"
   "hand_encoder/*" "decoder/*" --local-dir ComfyUI/models/lynnreal_hand/LynnReal-Hand-Fast-preview`.
3. Open `example_workflows/lynnreal_hand_convert_weights.json` (a single **LynnReal-Hand Convert Weights (run once)**
   node) and queue it. It writes
   `models/diffusion_models/lynnreal_hand_fast_bf16.safetensors` (file operation, no GPU, progress bar; skipped if the
   file already exists). Afterwards `transformer/` can be deleted. Press `R` so the loader list shows the new file.
4. Also needed: the text encoder and the video VAE in the table below.

## Models

All files the workflows use. Sizes are the download sizes.

**LynnReal-Hand** (all workflows except the hand video)

| file | size | put in | source |
|---|---|---|---|
| `transformer/` (`weights-00001` to `weights-00015.safetensors`, `adaln.safetensors`, `config.json`, `diffusion_pytorch_model.safetensors.index.json`) | 40.4 GB | `models/lynnreal_hand/LynnReal-Hand-Fast-preview/transformer/` | [shaohao011/LynnReal-Hand-Fast-preview](https://huggingface.co/shaohao011/LynnReal-Hand-Fast-preview/tree/main/transformer) |
| `hand_encoder/` (`encoder.safetensors`, `config.json`, `provenance.json`) | 5.9 MB | `models/lynnreal_hand/LynnReal-Hand-Fast-preview/hand_encoder/` | [shaohao011/LynnReal-Hand-Fast-preview](https://huggingface.co/shaohao011/LynnReal-Hand-Fast-preview/tree/main/hand_encoder) |
| `decoder/` (`weights.safetensors`, `config.json`, `SHA256SUMS.json`) | 723 MB | `models/lynnreal_hand/LynnReal-Hand-Fast-preview/decoder/` | [shaohao011/LynnReal-Hand-Fast-preview](https://huggingface.co/shaohao011/LynnReal-Hand-Fast-preview/tree/main/decoder) |
| `lynnreal_hand_fast_bf16.safetensors` | 40.4 GB | `models/diffusion_models/` | made by the convert workflow from `transformer/` (not downloadable; do not redistribute it) |
| [qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) | 15.7 GB | `models/text_encoders/` | Comfy-Org/MiniMax-H3 (CLIPLoader type `minimax`) |
| [minimax_h3_video_vae_int8_convrot.safetensors](https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/minimax_h3_video_vae_int8_convrot.safetensors) | 3.17 GB | `models/vae/` | **Kijai/MiniMax-H3-experimental** |

Download the three Fast-preview folders with the command in step 2 (the Hugging Face repository also holds about
3,500 benchmark files that are not needed). Comfy-Org/MiniMax-H3 has a different `minimax_h3_video_vae_int8_convrot`
(2.81 GB) that was not tested here; use Kijai's. The fp16 VAE
[minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors)
(5.21 GB) also works; select it in the VAE loader.

**Hand video** (`h3_hand_video_from_first_frame.json`, in addition to the text encoder and the video VAE above)

| file | size | put in | source |
|---|---|---|---|
| [minimax_h3_fl2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) | 21.0 GB | `models/diffusion_models/` | Comfy-Org/MiniMax-H3 |
| [pika_h3_flex_fl2va_v1_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/pika_h3_flex_fl2va_v1_bf16.safetensors) | 1.96 GB | `models/loras/` | Comfy-Org/MiniMax-H3 |

Follow the terms on each source page; the MiniMax H3 files and models derived from MiniMax H3 (LynnReal-Hand, the Pika
H3 Flex LoRA) are under the MiniMax H3 Community License (see License below).

## Nodes (category `LynnReal-Hand`)

`LynnRealHandConvertWeights` (run once), `LynnRealHandLoader`, `LynnRealHandAuxLoader` (encoder + decoder; leave
`weights_dir` empty to auto-detect, or give a folder name under `models/lynnreal_hand` / an absolute path),
`LynnRealHandConditioning` (text + first frame), `LynnRealHandEncode` (hand video), `LynnRealHandCamera`
(camera.npz / raw c2w / static), `LynnRealHandFastSampler` (`max_chunks` 1 = first 17 frames), `LynnRealHandDecode`.

Fixed by the checkpoint: 3 steps, sigma [1, 6/7, 0.6, 0], window 2, 960x544 canvas, frame spans 124/158/243/260.
Start ComfyUI with `--reserve-vram 9.0` (the K/V history lives on the GPU unless `kv_cache = cpu`).

![The eight LynnReal-Hand nodes](docs/images/nodes_lynnreal_hand.png)

## Example workflows

`example_workflows/` (drag the `.json` into ComfyUI; the `_api.json` files are the same graphs in API format):

- `lynnreal_hand_fast_1chunk.json`: first chunk only (17 frames, `max_chunks = 1`) to check the setup quickly.
- `lynnreal_hand_fast_full.json`: all chunks (124 frames for the example), `kv_cache = cpu`.
- `lynnreal_hand_fast_full_side.json`: the same with the files in `example_inputs/` (our own character in profile and
  a hand video made with `h3_hand_video_from_first_frame.json`), a matching caption and a static camera. Copy
  `example_inputs/lynnreal_hand_side_first_frame.png` and `example_inputs/lynnreal_hand_side_hand.mp4` to the ComfyUI
  `input` folder; it runs without the official example files.

The first two expect the first frame, the hand video and the camera file of the official example 01 in the ComfyUI `input`
folder as `lynnreal_hand_ex01_image.png`, `lynnreal_hand_ex01_hand.mp4` and `lynnreal_hand_ex01_camera.npz`
(not included here). They are `examples/01/image.png`, `examples/01/hand.mp4` and `examples/01/camera.npz` of
https://github.com/LynnReal-AI/LynnReal; copy them under the names above. The caption in the workflows is the prompt of
that example.

![lynnreal_hand_fast_full_side.json](docs/images/workflow_lynnreal_hand_fast_full.png)

`lynnreal_hand_fast_full_side.json` (`lynnreal_hand_fast_full.json` is the same graph with the example 01 files, its
caption and `mode = npz`).

- `h3_hand_video_from_first_frame.json`: makes a hand video for your own first frame with MiniMax H3 (core nodes only,
  see below).

### Making a hand video for your own first frame

LynnReal-Hand follows the hand video best when the hands in the first frame are already visible and the hand video
starts from the same hand positions. One way to get such a hand video without a hand-tracking or MANO setup:

1. Make a "hand render" of your first frame: same size, pure black background, only the two hands at the same
   position and pose, the person's left hand solid blue and the right hand solid red, cut at the wrist (like
   `examples/01/hand.mp4` of the official repository). An image editing model can do this from your first frame;
   check the overlay with your first frame before using it.
2. Put it in the ComfyUI `input` folder as `lynnreal_hand_my_hand_first_frame.png` (the hand render used for
   `example_inputs/lynnreal_hand_side_hand.mp4` is `example_inputs/lynnreal_hand_my_hand_first_frame.png`) and run
   `h3_hand_video_from_first_frame.json`. MiniMax H3 animates the coloured hands from that frame; the motion is
   described in the prompt of the `MiniMax H3 Image to Video` node (960x544, 124 frames, 6 steps with the Pika H3 Flex
   LoRA, `lcm` and the 6-step sigmas of the official Pika H3 Flex template). It also uses three core speed-up nodes:
   `MiniMax H3 Sigma Shift` (12 / 3), `Model Attention Backend` (comfy kitchen attention) and `Model Sparse Attention`
   (sol-attn, tau 1.3). Bypass them if your GPU does not support them; the result is close, about 1.6 times slower.
3. Use the result as the hand video of `lynnreal_hand_fast_full.json`, with your first frame, your own caption and
   `LynnRealHandCamera` set to `static`.

![h3_hand_video_from_first_frame.json](docs/images/workflow_h3_hand_video.png)

`h3_hand_video_from_first_frame.json`.

The models for this workflow are listed under [Models](#models).

Keep the motion inside what the body in the first frame can do (for a person in profile, keep both hands in front
of the body); hands moved behind or across the body come out with broken arms.

## Tested with

ComfyUI 0.46.4, PyTorch 2.11.0+cu130, Python 3.12 (Windows portable), RTX 4090 24GB, `--reserve-vram 9.0`, example 01:

| workflow | wall time | VRAM peak |
|---|---|---|
| `lynnreal_hand_fast_1chunk` (17 frames, `kv_cache = gpu`, first run incl. loading the 40.4GB BF16 file) | 381 s | 18.5 GB |
| `lynnreal_hand_fast_full` (124 frames, `kv_cache = cpu`, model already loaded) | 142 s | 18.4 GB |
| `h3_hand_video_from_first_frame` (960x544, 124 frames, 6 steps, speed-up nodes on, models already loaded) | 33 s | not measured |
| `lynnreal_hand_fast_full_side` (124 frames, `kv_cache = cpu`, int8 video VAE, model file in the OS file cache) | 174 s | not measured |

The two LynnReal-Hand rows of example 01 were measured with the fp16 video VAE. LynnReal-Hand uses the video VAE only
to encode the first frame (the output is decoded by its own Ultra-Fast-VAE), and the int8 file keeps the encoder in
fp32: with the same inputs and seed, the fp16 and int8 VAE gave identical frames.

Outputs are not bit-identical across ComfyUI versions; small differences grow chunk by chunk because each chunk is
generated from the previous ones.

## License
This repository is distributed under the MiniMax H3 Community License Agreement (see LICENSE and NOTICE).
It contains code derived from LynnReal-AI/LynnReal, which is licensed under the same agreement. It does not include
any model weights, converted weights or official example assets; download them from their owners and follow their
terms. The files in `example_inputs/` are our own: the first frame and the hand render were made with an image
generation model, and the hand video with MiniMax H3 (`h3_hand_video_from_first_frame.json`); metadata was removed.

- Applicable Territory: worldwide except the European Union, the United Kingdom, the Republic of Korea and the
  United States of America. Do not use, reproduce, modify, distribute or display this repository or any Output
  produced with it in the Excluded Territories (Sections II, III, V.4, Exhibit A.1).
- The Acceptable Use Policy (Exhibit A) and Section V apply to every user of this repository, and to anyone you
  pass it to (Section V.2). You may not use this software, the model or its Outputs to improve another AI model (V.3).
- Commercial products or services with more than USD 20 million yearly revenue need prior written authorization
  from MiniMax (IV.1). A commercial product or service using it must display "MiniMax H3" on its user interface (IV.2).
- Powered by MiniMax H3.
- The converted weight file written by the convert node inherits the license of the weights: local use only, do not redistribute it.
- `h3_hand_video_from_first_frame.json` uses MiniMax H3 and the Pika H3 Flex LoRA (a derivative of MiniMax H3); the
  same agreement and territory apply to them and to the hand videos they produce.

## Files

| file | role |
|---|---|
| `converter.py` | one-time transformer conversion (diffusers layout -> ComfyUI layout), also runnable standalone |
| `engine.py` | causal W2 rollout: prefix, per-chunk hand prefill / 3 flow-map steps / commit, raw-K cache, RoPE + camera PRoPE |
| `model.py` | `LynnRealHandModel` (H3 image-style stack, AdaLN tables, (t, r) time MLP mix) and the ModelPatcher loader |
| `aux_models.py` | taeh3 hand encoder (ComfyUI's TAEHV) and the Ultra-Fast-VAE decoder port |
| `nodes.py` | 8 nodes |
| `example_workflows/` | the workflows above (weight conversion, LynnReal-Hand 1 chunk / full / full with `example_inputs`, hand video), UI and API format |
| `example_inputs/` | first frame, hand render and hand video for `lynnreal_hand_fast_full_side.json` / `h3_hand_video_from_first_frame.json` |
| `docs/images/` | screenshots used in this README (the character in the workflow capture is our own image, not from the official examples) |
