"""Convert the released LynnReal-Hand-Fast-preview transformer (diffusers layout) to one ComfyUI-layout file.

File operations only (no GPU).  Streams tensor by tensor, so peak RAM stays at a few hundred MB.
Used by the LynnRealHandConvertWeights node; also runnable standalone:

  python converter.py --src <LynnReal-Hand-Fast-preview dir> --out <ComfyUI>/models/diffusion_models/lynnreal_hand_fast_bf16.safetensors

Mapping (names of the native ComfyUI MiniMax-H3 checkpoints):
  proj_in -> video_patch_proj, context_embedder -> condition_proj, time_embedder.linear_1/2 -> time_embedder.proj_in/out,
  delta_embedding.linear_1/2 -> delta_embedding.proj_in/out, norm_out.{norm,linear} -> final_layer.{norm,adaln_proj.linear},
  proj_out -> final_layer.video_out, transformer_blocks.N.attn.to_q/k/v -> blocks.N.attn.qkv_proj (q;k;v on dim 0),
  to_out.0 -> out_proj, norm_q/norm_k -> q_norm/k_norm, ff.net.0.proj -> mlp.fc1 (halves swapped, see --fc1-order),
  ff.net.2 -> mlp.fc2, token_refiner.refiner_blocks -> token_refiner.blocks, adaln.safetensors tables ->
  blocks.N.adaln_proj.table_k, rope.inv_freq generated.  Audio projections are dropped (Fast runs without audio).
"""
import argparse
import json
import math
import os
import re
import struct
import sys

import torch
from safetensors import safe_open

DT = {torch.bfloat16: "BF16", torch.float32: "F32", torch.float16: "F16", torch.int8: "I8", torch.uint8: "U8"}
ST2TORCH = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
SIMPLE = {
    "proj_in.weight": "video_patch_proj.weight", "proj_in.bias": "video_patch_proj.bias",
    "context_embedder.weight": "condition_proj.weight", "context_embedder.bias": "condition_proj.bias",
    "token_refiner.final_norm.weight": "token_refiner.final_norm.weight",
    "norm_out.norm.weight": "final_layer.norm.weight",
    "norm_out.linear.weight": "final_layer.adaln_proj.linear.weight",
    "norm_out.linear.bias": "final_layer.adaln_proj.linear.bias",
    "proj_out.weight": "final_layer.video_out.weight", "proj_out.bias": "final_layer.video_out.bias",
    "time_embedder.linear_1.weight": "time_embedder.proj_in.weight", "time_embedder.linear_1.bias": "time_embedder.proj_in.bias",
    "time_embedder.linear_2.weight": "time_embedder.proj_out.weight", "time_embedder.linear_2.bias": "time_embedder.proj_out.bias",
    "delta_embedding.linear_1.weight": "delta_embedding.proj_in.weight", "delta_embedding.linear_1.bias": "delta_embedding.proj_in.bias",
    "delta_embedding.linear_2.weight": "delta_embedding.proj_out.weight", "delta_embedding.linear_2.bias": "delta_embedding.proj_out.bias",
}
DROP = ("audio_proj_in.", "audio_proj_out.")
ADALN_TABLES = 5


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def block_map(prefix_src, prefix_dst, rest):
    """Map the part after '<transformer_blocks|refiner_blocks>.N.'; returns (dst_suffix, kind)."""
    if rest in ("attn.to_q.weight",):
        return "attn.qkv_proj.weight", "qkv"
    if rest in ("attn.to_k.weight", "attn.to_v.weight"):
        return None, "skip"
    table = {"attn.to_out.0.weight": "attn.out_proj.weight", "attn.norm_q.weight": "attn.q_norm.weight",
             "attn.norm_k.weight": "attn.k_norm.weight", "ff.net.2.weight": "mlp.fc2.weight",
             "norm1.weight": "norm1.weight", "norm2.weight": "norm2.weight"}
    if rest == "ff.net.0.proj.weight":
        return "mlp.fc1.weight", "fc1"
    if rest in table:
        return table[rest], "copy"
    raise KeyError(rest)


def plan(src, fc1_order):
    tdir = os.path.join(src, "transformer")
    index = json.load(open(os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
    cfg = json.load(open(os.path.join(tdir, "config.json")))
    headers = {}
    def hdr(shard):
        if shard not in headers:
            headers[shard] = read_header(os.path.join(tdir, shard))
        return headers[shard]
    entries = {}   # dst -> dict(kind, srcs, dtype, shape)
    for k, shard in index.items():
        if ".adaln_proj.table_" in k:      # listed in the index too; read from adaln.safetensors below
            continue
        info = hdr(shard)[k]
        dtype, shape = info["dtype"], info["shape"]
        if k.startswith(DROP):
            continue
        if k in SIMPLE:
            entries[SIMPLE[k]] = dict(kind="copy", srcs=[(shard, k)], dtype=dtype, shape=shape)
            continue
        m = re.match(r"(transformer_blocks|token_refiner\.refiner_blocks)\.(\d+)\.(.*)$", k)
        if m:
            kind_prefix, n, rest = m.groups()
            dst_prefix = "blocks" if kind_prefix == "transformer_blocks" else "token_refiner.blocks"
            suffix, kind = block_map(kind_prefix, dst_prefix, rest)
            if kind == "skip":
                continue
            name = f"{dst_prefix}.{n}.{suffix}"
            if kind == "qkv":
                srcs = []
                for part in ("to_q", "to_k", "to_v"):
                    kk = f"{kind_prefix}.{n}.attn.{part}.weight"
                    srcs.append((index[kk], kk))
                entries[name] = dict(kind="qkv", srcs=srcs, dtype=dtype, shape=[shape[0] * 3, shape[1]])
            else:
                entries[name] = dict(kind="fc1" if (kind == "fc1" and fc1_order == "swap") else "copy",
                                     srcs=[(shard, k)], dtype=dtype, shape=shape)
            continue
        raise KeyError(f"unmapped tensor {k}")
    # adaln tables
    adaln_path = os.path.join(tdir, "adaln.safetensors")
    ah = read_header(adaln_path)
    for k, info in ah.items():
        m = re.match(r"transformer_blocks\.(\d+)\.adaln_proj\.(table_\d+)$", k)
        if not m:
            raise KeyError(f"unexpected adaln tensor {k}")
        entries[f"blocks.{m.group(1)}.adaln_proj.{m.group(2)}"] = dict(
            kind="adaln", srcs=[("adaln.safetensors", k)], dtype=info["dtype"], shape=info["shape"])
    hidden = entries["video_patch_proj.weight"]["shape"][0]
    entries["rope.inv_freq"] = dict(kind="rope", srcs=[], dtype="F32", shape=[16])
    rows = sorted({tuple(v["shape"][:1]) for k, v in entries.items() if re.match(r"blocks\.0\.adaln_proj\.table_\d+$", k)})
    adaln_rows = [entries[f"blocks.0.adaln_proj.table_{i}"]["shape"][0] // 3 for i in range(ADALN_TABLES)]
    return tdir, entries, cfg, hidden, adaln_rows


def nbytes(dtype, shape):
    n = 1
    for s in shape:
        n *= s
    return n * {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "U8": 1}[dtype]


def load(tdir, handles, srcs, kind):
    def get(shard, key):
        if shard not in handles:
            handles[shard] = safe_open(os.path.join(tdir, shard), framework="pt", device="cpu")
        return handles[shard].get_tensor(key)
    if kind == "qkv":
        return torch.cat([get(*s) for s in srcs], dim=0)
    t = get(*srcs[0])
    if kind == "fc1":
        a, b = t.chunk(2, dim=0)
        t = torch.cat((b, a), dim=0)           # diffusers SwiGLU [value, gate] -> native [gate, up]
    return t


def convert(src, out, fc1_order="swap", dry_run=False, progress=None):
    """Write ``out`` (ComfyUI layout) from the HF-layout directory ``src``.  progress(done, total) is optional."""
    return _convert(src, out, fc1_order, dry_run, progress)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory with transformer/ (HF layout)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fc1-order", choices=["swap", "keep"], default="swap",
                    help="swap the two halves of ff.net.0.proj (diffusers [value,gate] -> native [gate,up])")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    convert(args.src, args.out, args.fc1_order, args.dry_run, lambda i, n: print(f"  {i}/{n}", flush=True) if i % 100 == 0 else None)
    return 0


def _convert(src, out, fc1_order, dry_run, progress):
    args = argparse.Namespace(src=src, out=out, fc1_order=fc1_order, dry_run=dry_run)
    tdir, entries, cfg, hidden, adaln_rows = plan(args.src, args.fc1_order)
    inv = 1.0 / (cfg.get("rope_theta", 10000.0) ** (torch.arange(0, 2 * cfg.get("rope_freq_dim", 16), 2, dtype=torch.float32) / (2 * cfg.get("rope_freq_dim", 16))))
    meta = {"lynnreal_hand": json.dumps({"variant": "fast", "adaln_rows": adaln_rows, "anyflow_gate": cfg.get("anyflow_gate", 0.25),
                                         "fc1_order": args.fc1_order, "source": "shaohao011/LynnReal-Hand-Fast-preview",
                                         "adaln_schedule": cfg.get("adaln_schedule")}),
            "notice": "Derived from LynnReal-Hand-Fast-preview / MiniMax H3 (MiniMax H3 Community License). Local use only.",
            "format": "pt"}
    order = sorted(entries)
    header, offset = {"__metadata__": meta}, 0
    for k in order:
        e = entries[k]
        size = nbytes(e["dtype"], e["shape"])
        header[k] = {"dtype": e["dtype"], "shape": e["shape"], "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    print(f"{len(order)} tensors, {offset / 1e9:.2f} GB, hidden {hidden}, adaln rows {adaln_rows}")
    if args.dry_run:
        return offset
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".part"
    handles = {}
    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(blob)))
            f.write(blob)
            for i, k in enumerate(order):
                e = entries[k]
                t = inv.clone() if e["kind"] == "rope" else load(tdir, handles, e["srcs"], e["kind"])
                want = ST2TORCH[e["dtype"]]
                if t.dtype != want or list(t.shape) != e["shape"]:
                    raise RuntimeError(f"{k}: planned {e['dtype']}{e['shape']} got {t.dtype}{list(t.shape)}")
                f.write(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
                if progress is not None:
                    progress(i + 1, len(order))
    except BaseException:
        handles.clear()
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    handles.clear()
    os.replace(tmp, args.out)
    print("[LynnReal-Hand] wrote", args.out, os.path.getsize(args.out), flush=True)
    return os.path.getsize(args.out)


if __name__ == "__main__":
    sys.exit(main())
