# Derived from LynnReal-AI/LynnReal (MiniMax H3 Community License); modified for ComfyUI by the ComfyUI-LynnReal-Hand authors.
# See LICENSE and NOTICE.
"""Small side models of LynnReal-Hand Fast: the compact hand encoder (taeh3) and the Ultra-Fast-VAE decoder.

* hand encoder: ComfyUI's own ``comfy.taesd.taehv.TAEHV`` (24 latent channels = the MiniMax-H3 variant) already has the
  same encoder stack; the released ``encoder.safetensors`` loads into ``taehv.encoder`` one to one.
* decoder: a plain-torch port of the released thin ViT decoder (tiling, blending and the ThinDecoder blocks follow the official code closely) (fixed 16x16-latent tiles, fixed RoPE table).
"""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

CANVAS_H, CANVAS_W = 544, 960            # decode canvas of the 960x540 recipe (two rows cropped top and bottom)
LAT_H, LAT_W = CANVAS_H // 16, CANVAS_W // 16
TILE = 256
TILE_OVERLAP = 64

# numbers of decoder/config.json (thin-h3-export-v3); read from the file when it sits next to the weights
DEFAULT_DECODER = dict(
    width=2048, heads=8, head_dim=64, ffn=1536, layers=26, latent_channels=24, out_channels=3, patch_size=16,
    patch_size_t=4, register_tokens=4, norm_eps=1e-5, rope_shape=[1, 1285, 1, 48],
)
LATENT_MEAN = [0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
               -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
               -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
               -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
               -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
               -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264]
LATENT_STD = [1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
              1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
              0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
              0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
              2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
              3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523]
PIXEL_MEAN = [0.485, 0.456, 0.406]
PIXEL_STD = [0.229, 0.224, 0.225]


# ------------------------------------------------------------------------------------------------ hand encoder
class HandEncoder:
    """taeh3 encoder: RGB [T,H,W,3] (0..1) -> hand latents [24, L, H/16, W/16] (normalised H3 latent space)."""

    def __init__(self, path: str, device=None):
        from safetensors.torch import load_file
        from comfy.taesd.taehv import TAEHV
        self.net = TAEHV(24, parallel=True)
        state = load_file(path, device="cpu")
        self.net.encoder.load_state_dict(state, strict=True)
        self.net.encoder.eval().requires_grad_(False)
        self.device = device

    def to(self, device):
        self.net.encoder.to(device)
        self.device = device
        return self

    @torch.no_grad()
    def encode(self, frames: torch.Tensor, amp: bool = True):
        """frames [T,H,W,3] float 0..1.  17-frame groups (the last one may hold 5), each encoded on its own with
        three zero frames in front; returns [24, L, H/16, W/16] float32 (L = 5 per 17 frames, 2 for a 5-frame tail)."""
        from comfy.taesd.taehv import apply_model_with_memblocks
        t = frames.shape[0]
        outs = []
        for start in range(0, t, 17):
            g = frames[start:start + 17]
            if g.shape[0] not in (17, 5):
                raise ValueError(f"hand video must be 17k + 5 frames, got a group of {g.shape[0]}")
            x = g.permute(0, 3, 1, 2)[None].to(self.device, torch.float32)           # [1,T,3,H,W]
            x = F.pad(x, (0, 0, 0, 0, 0, 0, 3, 0))                                    # 3 zero frames in front
            ctx = torch.autocast("cuda", dtype=torch.float16) if (amp and x.is_cuda) else torch.autocast("cpu", enabled=False)
            with ctx:
                y = apply_model_with_memblocks(self.net.encoder, x, True, False, patch_size=2)   # [1,n,24,h,w]
            outs.append(y[0].float().permute(1, 0, 2, 3))                              # [24,n,h,w]
        return torch.cat(outs, dim=1)


# ------------------------------------------------------------------------------------------------ decoder
class _Attention(nn.Module):
    def __init__(self, width, heads, head_dim, eps):
        super().__init__()
        self.heads, self.head_dim, self.eps = heads, head_dim, eps
        self.to_qkv = nn.Linear(width, 3 * heads * head_dim)
        self.to_out = nn.ModuleList([nn.Linear(heads * head_dim, width), nn.Identity()])

    def forward(self, x, cos, sin):
        b, n, _ = x.shape
        qkv = self.to_qkv(x).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = F.rms_norm(q.float(), (self.head_dim,), eps=self.eps).to(q.dtype)      # no learnable scale
        k = F.rms_norm(k.float(), (self.head_dim,), eps=self.eps).to(k.dtype)
        w = cos.shape[-1]
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)

        def rot(t):
            a, c = t[..., :w].chunk(2, -1)
            return torch.cat((t[..., :w] * cos + torch.cat((-c, a), -1) * sin, t[..., w:]), -1)

        q, k = rot(q), rot(k)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        o = o.transpose(1, 2).reshape(b, n, self.heads * self.head_dim)
        return self.to_out[0](o)


class _SwiGLU(nn.Module):
    def __init__(self, width, ffn):
        super().__init__()
        self.proj = nn.Linear(width, 2 * ffn)

    def forward(self, x):
        value, gate = self.proj(x).chunk(2, dim=-1)
        return value * F.silu(gate)


class _FeedForward(nn.Module):
    def __init__(self, width, ffn):
        super().__init__()
        self.net = nn.ModuleList([_SwiGLU(width, ffn), nn.Identity(), nn.Linear(ffn, width)])

    def forward(self, x):
        for m in self.net:
            x = m(x)
        return x


class _Block(nn.Module):
    def __init__(self, width, heads, head_dim, ffn, eps):
        super().__init__()
        self.norm1 = nn.RMSNorm(width, eps=eps)
        self.norm2 = nn.RMSNorm(width, eps=eps)
        self.attn = _Attention(width, heads, head_dim, eps)
        self.ff = _FeedForward(width, ffn)
        self.scale1 = nn.Parameter(torch.zeros(width))
        self.scale2 = nn.Parameter(torch.zeros(width))

    def forward(self, x, cos, sin):
        n = self.norm1(x.float()).to(x.dtype)
        x = x + self.attn(n, cos, sin) * self.scale1
        n = self.norm2(x.float()).to(x.dtype)
        return x + self.ff(n) * self.scale2


class _Rope(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.register_buffer("cosine", torch.empty(shape))
        self.register_buffer("sine", torch.empty(shape))


class ThinDecoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = c["width"]
        self.c = c
        self.proj_in = nn.Linear(c["latent_channels"], w)
        self.register_tokens = nn.Parameter(torch.zeros(1, c["register_tokens"], w))
        self.rope = _Rope(c["rope_shape"])
        self.transformer_blocks = nn.ModuleList(
            [_Block(w, c["heads"], c["head_dim"], c["ffn"], c["norm_eps"]) for _ in range(c["layers"])])
        self.norm_out = nn.LayerNorm(w, eps=c["norm_eps"])
        self.proj_out = nn.Linear(w, c["out_channels"] * c["patch_size_t"] * c["patch_size"] ** 2)

    def forward(self, z):
        """z [B,24,t,h,w] (t=5, h=w=16) -> [B,3,t*4,h*16,w*16]."""
        b, ch, t, h, w = z.shape
        x = self.proj_in(z.permute(0, 2, 3, 4, 1).reshape(b, t * h * w, ch))
        count = x.shape[1]
        x = torch.cat((x, self.register_tokens.expand(b, -1, -1).to(x.dtype), torch.zeros_like(x[:, :1])), 1)
        if x.shape[1] != self.rope.cosine.shape[1]:
            raise ValueError(f"decoder tile has {x.shape[1]} tokens, rope table {self.rope.cosine.shape[1]}")
        cos, sin = self.rope.cosine, self.rope.sine
        for blk in self.transformer_blocks:
            x = blk(x, cos, sin)
        x = self.proj_out(self.norm_out(x.float()).to(x.dtype))[:, :count]
        p, pt, oc = self.c["patch_size"], self.c["patch_size_t"], self.c["out_channels"]
        x = x.reshape(b, t, h, w, oc, pt, p, p).permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return x.reshape(b, oc, t * pt, h * p, w * p)


def split_tiles(length: int, size: int, overlap: int, ratio: int = 16):
    if size >= length:
        return [0], [length], []
    count = math.ceil(length / size)
    while size * count - overlap * (count - 1) - length < 0:
        count += 1
    overlaps = [overlap] * (count - 1)
    remaining = size * count - sum(overlaps) - length
    for i in range(remaining // ratio):
        overlaps[i % (count - 1)] += ratio
    starts = [0]
    for o in overlaps:
        starts.append(starts[-1] + size - o)
    return starts, [size] * count, overlaps


def _blend(a, b, extent, dim):
    extent = min(a.shape[dim], b.shape[dim], extent)
    pos = torch.arange(extent, device=b.device, dtype=b.dtype)
    shape = [1] * a.ndim
    shape[dim] = extent
    wa = (1 - pos / extent).view(shape)
    wb = (pos / extent).view(shape)
    sa = [slice(None)] * a.ndim
    sb = list(sa)
    sa[dim] = slice(-extent, None)
    sb[dim] = slice(0, extent)
    value = a[tuple(sa)] * wa + b[tuple(sb)] * wb
    if extent == b.shape[dim]:
        return value
    rest = [slice(None)] * b.ndim
    rest[dim] = slice(extent, None)
    return torch.cat((value, b[tuple(rest)]), dim=dim)


def _stitch(tiles, y_overlap, x_overlap):
    rows = []
    for i, row in enumerate(tiles):
        cols = []
        for j, tile in enumerate(row):
            if i and y_overlap[i - 1] > 0:
                tile = _blend(tiles[i - 1][j], tile, y_overlap[i - 1], -2)
            if j and x_overlap[j - 1] > 0:
                tile = _blend(row[j - 1], tile, x_overlap[j - 1], -1)
            if i < len(tiles) - 1 and y_overlap[i] > 0:
                tile = tile[..., :-y_overlap[i], :]
            if j < len(row) - 1 and x_overlap[j] > 0:
                tile = tile[..., :, :-x_overlap[j]]
            cols.append(tile)
        rows.append(torch.cat(cols, dim=-1))
    return torch.cat(rows, dim=-2)


class UltraFastDecoder:
    """Latent chunks [1,24,5|2,34,60] (normalised) -> RGB [17|5, 540, 960, 3] float 0..1."""

    def __init__(self, weights_path: str, config: dict | None = None, device=None, dtype=torch.float16):
        from safetensors.torch import load_file
        cfg_path = os.path.join(os.path.dirname(weights_path), "config.json")
        cfg = dict(DEFAULT_DECODER)
        norm = dict(latent_mean=LATENT_MEAN, latent_std=LATENT_STD, pixel_mean=PIXEL_MEAN, pixel_std=PIXEL_STD)
        if config is None and os.path.isfile(cfg_path):
            doc = json.load(open(cfg_path))
            cfg.update(doc.get("model", {}))
            norm.update(doc.get("normalization", {}))
        elif config:
            cfg.update(config)
        state = load_file(weights_path, device="cpu")
        dec = ThinDecoder(cfg)
        dec.load_state_dict({k[len("decoder."):]: v for k, v in state.items() if k.startswith("decoder.")}, strict=True)
        self.post = nn.Conv3d(24, 24, 1)
        self.post.load_state_dict({k[len("post."):]: v for k, v in state.items() if k.startswith("post.")}, strict=True)
        self.dec = dec.eval().requires_grad_(False)
        self.post.eval().requires_grad_(False)
        self.norm = {k: torch.tensor(v, dtype=torch.float32) for k, v in norm.items()}
        self.dtype = dtype
        self.device = device
        self.ys, self.hs, self.yo = split_tiles(CANVAS_H, TILE, TILE_OVERLAP)
        self.xs, self.ws, self.xo = split_tiles(CANVAS_W, TILE, TILE_OVERLAP)
        if any(v != TILE for v in self.hs + self.ws):
            raise ValueError("canvas does not tile into full 16x16 latent tiles")

    def to(self, device, dtype=None):
        self.dtype = dtype or self.dtype
        self.dec.to(device=device, dtype=self.dtype)
        self.post.to(device=device, dtype=self.dtype)
        # fixed RoPE tables and the two norm layers stay fp32 (as stored)
        for blk in self.dec.transformer_blocks:
            blk.norm1.float(); blk.norm2.float()
        self.dec.norm_out.float()
        self.dec.rope.float()
        self.device = device
        return self

    @torch.no_grad()
    def decode(self, z: torch.Tensor):
        """z [1,24,n,34,60] normalised latents, n = 5 (17 frames) or 2 (5 frames)."""
        if tuple(z.shape[:2]) != (1, 24) or tuple(z.shape[-2:]) != (LAT_H, LAT_W):
            raise ValueError(f"decoder expects [1,24,n,{LAT_H},{LAT_W}], got {tuple(z.shape)}")
        n = z.shape[2]
        if n not in (2, 5):
            raise ValueError("only full 5-latent chunks or the 2-latent tail are decodable")
        z = z.to(self.device, torch.float32)
        if n == 2:
            z = F.pad(z, (0, 0, 0, 0, 0, 3))
        mean = self.norm["latent_mean"].to(z.device).view(1, 24, 1, 1, 1)
        std = self.norm["latent_std"].to(z.device).view(1, 24, 1, 1, 1)
        z = (z * std + mean).to(self.dtype)
        tiles = [z[..., y // 16:(y + h) // 16, x // 16:(x + w) // 16]
                 for y, h in zip(self.ys, self.hs) for x, w in zip(self.xs, self.ws)]
        raw = self.dec(self.post(torch.cat(tiles)))
        pieces = list(raw.split(1))
        rows = [pieces[i:i + len(self.xs)] for i in range(0, len(pieces), len(self.xs))]
        out = _stitch(rows, self.yo, self.xo)                                         # [1,3,20,544,960]
        frames = 17 if n == 5 else 5
        out = out[:, :, 3:3 + frames, 2:-2]
        pm = self.norm["pixel_mean"].to(out.device).view(1, 3, 1, 1, 1)
        ps = self.norm["pixel_std"].to(out.device).view(1, 3, 1, 1, 1)
        out = (out.float() * ps + pm).clamp(0, 1)
        return out[0].permute(1, 2, 3, 0).contiguous()                                 # [T,540,960,3]
