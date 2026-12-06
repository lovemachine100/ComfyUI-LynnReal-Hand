# Derived from LynnReal-AI/LynnReal (MiniMax H3 Community License); modified for ComfyUI by the ComfyUI-LynnReal-Hand authors.
# See LICENSE and NOTICE.
"""Causal W2 chunk engine for LynnReal-Hand Fast, written for ComfyUI in plain torch.

Written after reading the official LynnReal implementation; parts (KV cache eviction, sigma schedule, the chunk loop)
follow its structure closely and are treated as derived from it (MiniMax H3 Community License; this is not a
clean-room implementation).  The engine drives a ``LynnRealHandModel`` (model.py) chunk by chunk:

    prefix  : text + first-frame anchor rows -> raw K/V per layer
    per chunk: hand rows (K/V), 3 noisy flow-map steps, commit of the clean chunk into the history

Keys are cached *raw* (after the per-head RMS norm, before RoPE / PRoPE); RoPE and the camera PRoPE are re-applied to
the whole key set on every call, with a sliding local clock for the window.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

# fixed normalised intrinsics of the H3 camera contract (focal only; the principal point is unused)
H3_FX = 969.6969696969696 / (960.0 * 2.0)
H3_FY = 969.6969696969696 / (540.0 * 2.0)
FRAME_RESCALE = 5.0 / 3.0
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
CHUNK_LATENTS = 5
ROPE_DIM = 96          # head dims [0:96) carry MM-RoPE, [96:128) the camera PRoPE suffix
CAMERA_DIM = 32
FAST_STEPS = 3
WINDOW = 2


# --------------------------------------------------------------------------------------------- positions
def spatial_axis(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    n = dim // patch
    return (left + torch.arange(n, dtype=torch.float64) * (ratio / n)) * 32.0


def frame_grid(lat_h: int, lat_w: int) -> torch.Tensor:
    """(h, w) coordinate of every 2x2 patch row of one latent frame, row-major.  [rows, 2] float64."""
    area = math.sqrt(lat_h * lat_w)
    hh, ww = torch.meshgrid(spatial_axis(lat_h, 2, area), spatial_axis(lat_w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)


def temporal_spans(n: int):
    return [FRAME_RESCALE * FRAME_PER_TOKEN[i % 5] for i in range(n)]


@dataclass
class Layout:
    """Rotary positions of the Fast window layout.

    text rows   : t = 0..L-1
    anchor rows : t = L (the first hand slot), spatial grid of the canvas
    hand rows   : first chunk's slots, reused by every chunk: t = L + exclusive cumsum of the 5/3*(1,4,4,4,4) spans
    noisy/history rows of window slot s: hand slots shifted by (s + 1) * 17 * 5/3
    """
    text_len: int
    lat_h: int
    lat_w: int
    total_latents: int
    grid: torch.Tensor = field(init=False)
    rows: int = field(init=False)

    def __post_init__(self):
        self.grid = frame_grid(self.lat_h, self.lat_w)
        self.rows = self.grid.shape[0]

    # -- prefix
    def text_positions(self):
        p = torch.zeros(self.text_len, 3, dtype=torch.float64)
        p[:, 0] = torch.arange(self.text_len, dtype=torch.float64)
        return p

    def anchor_positions(self):
        p = torch.zeros(self.rows, 3, dtype=torch.float64)
        p[:, 0] = float(self.text_len)
        p[:, 1:] = self.grid
        return p

    # -- chunks
    def hand_positions(self, n: int):
        """Rows of ``n`` (<= 5) latent frames on the local hand clock."""
        spans = temporal_spans(CHUNK_LATENTS)
        times = float(self.text_len) + torch.tensor([0.0] + spans[:-1], dtype=torch.float64).cumsum(0)
        times = times[:n]
        p = torch.empty(n * self.rows, 3, dtype=torch.float64)
        p[:, 0] = times.repeat_interleave(self.rows)
        p[:, 1:] = self.grid.repeat(n, 1)
        return p

    def chunk_length(self, index: int) -> int:
        return min(CHUNK_LATENTS, self.total_latents - index * CHUNK_LATENTS)

    def window_positions(self, current: int, chunk: int, window: int = WINDOW):
        """Positions of ``chunk`` while ``current`` is the chunk being generated."""
        first = max(0, current - window + 1)
        if not first <= chunk <= current:
            raise ValueError("chunk outside the local window")
        p = self.hand_positions(self.chunk_length(chunk)).clone()
        p[:, 0] += (chunk - first + 1) * 17 * FRAME_RESCALE
        return p


# --------------------------------------------------------------------------------------------- rope / prope
def rope_cos_sin(inv_freq: torch.Tensor, positions: torch.Tensor, dtype):
    """positions [S,3] float64 -> cos, sin [S, 96] (computed in fp32, rounded to ``dtype`` like the reference)."""
    pos = positions.to(torch.float32).to(inv_freq.device)
    per_axis = pos.unsqueeze(-1) * inv_freq.to(torch.float32).view(1, 1, -1)       # [S,3,16]
    half = per_axis.flatten(1)                                                     # [S,48] = t | h | w
    ang = torch.cat((half, half), dim=-1)                                          # [S,96]
    return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [S,H,D]; rotate the leading 96 channels (rotate-half), pass the rest through."""
    rot, rest = x[..., :ROPE_DIM], x[..., ROPE_DIM:]
    x1, x2 = rot.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    out = rot * cos[:, None, :] + rotated * sin[:, None, :]
    return torch.cat((out, rest), dim=-1)


def _invert_se3(v):
    out = torch.zeros_like(v)
    rot = v[..., :3, :3].transpose(-1, -2)
    out[..., :3, :3] = rot
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", rot, v[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def _lift3(k):
    out = k.new_zeros((*k.shape[:-2], 4, 4))
    out[..., :3, :3] = k
    out[..., 3, 3] = 1.0
    return out


def logd4(views: torch.Tensor) -> torch.Tensor:
    """Zero-safe translation compression t * log1p(|t|) / (4|t|); computed in fp32, returned in the input dtype."""
    t = views[..., :3, 3].float()
    n = torch.linalg.vector_norm(t, dim=-1, keepdim=True)
    safe = n.clamp_min(torch.finfo(torch.float32).tiny)
    scale = torch.where(n > 0, torch.log1p(n) / (4.0 * safe), torch.zeros_like(n))
    out = views.clone()
    out[..., :3, 3] = (t * scale).to(views.dtype)
    return out


class CameraTables:
    """Per latent frame 4x4 transforms for the camera suffix, computed in the feature dtype like the reference."""

    def __init__(self, viewmats: torch.Tensor, dtype, device):
        v = viewmats.to(device=device, dtype=dtype)
        v = logd4(v)
        n = v.shape[0]
        k = torch.zeros((n, 3, 3), device=device, dtype=dtype)
        k[:, 0, 0] = H3_FX
        k[:, 1, 1] = H3_FY
        k[:, 2, 2] = 1.0
        kinv = torch.zeros_like(k)
        kinv[:, 0, 0] = 1.0 / k[:, 0, 0]
        kinv[:, 1, 1] = 1.0 / k[:, 1, 1]
        kinv[:, 0, 2] = -k[:, 0, 2] / k[:, 0, 0]
        kinv[:, 1, 2] = -k[:, 1, 2] / k[:, 1, 1]
        kinv[:, 2, 2] = 1.0
        proj = torch.einsum("...ij,...jk->...ik", _lift3(k), v)
        self.q = proj.transpose(-1, -2).contiguous()                                   # applied to queries
        self.kv = torch.einsum("...ij,...jk->...ik", _invert_se3(v), _lift3(kinv)).contiguous()   # keys / values
        self.out = proj.contiguous()                                                   # attention output


def _project(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """x [N,H,32], m [N,4,4]: apply each 4x4 to the eight 4-vectors of the suffix."""
    n, h, w = x.shape
    xr = x.reshape(n, h, w // 4, 4)
    return torch.einsum("nij,nhpj->nhpi", m.to(x.dtype), xr).reshape(n, h, w)


@dataclass
class Cam:
    """Camera attachment of a row segment: latent-frame id per row and a mask of rows that carry a camera."""
    frame: torch.Tensor     # [N] long
    mask: torch.Tensor      # [N] bool

    def any(self) -> bool:
        return bool(self.mask.any())


def cat_cam(parts):
    return Cam(torch.cat([p.frame for p in parts]), torch.cat([p.mask for p in parts]))


# --------------------------------------------------------------------------------------------- KV cache
@dataclass
class KV:
    prefix: dict = field(default_factory=dict)                  # layer -> (k, v)
    hands: dict = field(default_factory=dict)                   # layer -> {chunk: (k, v)}
    history: dict = field(default_factory=dict)                 # layer -> {chunk: (k, v)}

    def evict(self, index: int, window: int = WINDOW):
        for parts in self.history.values():
            for j in list(parts):
                if j < index - window + 1:
                    del parts[j]
        for parts in self.hands.values():
            for j in list(parts):
                if j < index:
                    del parts[j]

    def clear(self):
        self.prefix.clear(); self.hands.clear(); self.history.clear()

    def nbytes(self):
        total = 0
        for d in (self.prefix,):
            total += sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in d.values())
        for d in (self.hands, self.history):
            for parts in d.values():
                total += sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in parts.values())
        return total


# --------------------------------------------------------------------------------------------- engine
class HandEngine:
    """Runs the DiT blocks of a ``LynnRealHandModel`` in the four call modes."""

    def __init__(self, model, layout: Layout, viewmats: torch.Tensor, device, dtype=torch.bfloat16,
                 kv_device=None, sdpa=None):
        self.model = model
        self.layout = layout
        self.device = device
        self.dtype = dtype
        self.kv_device = kv_device or device
        self.kv = KV()
        self.cams = CameraTables(viewmats, dtype, device)
        self.total_frames = viewmats.shape[0]
        self.sdpa = sdpa or F.scaled_dot_product_attention
        self._pos = {}
        if hasattr(model, "ensure_buffers"):
            model.ensure_buffers(device)
        inv = model.rope.inv_freq
        self.inv_freq = inv.to(device=device)

    # -- helpers ---------------------------------------------------------------------------------
    def _dev(self, p):
        return p.to(self.device)

    def _cam_frames(self, index: int):
        n = self.layout.chunk_length(index)
        rows = self.layout.rows
        ids = torch.arange(index * CHUNK_LATENTS, index * CHUNK_LATENTS + n, device=self.device)
        return Cam(ids.repeat_interleave(rows), torch.ones(n * rows, dtype=torch.bool, device=self.device))

    def _transform(self, x, cam: Cam, which: str, pos_cos_sin=None):
        """Apply the camera suffix transform in place on the rows selected by cam.mask."""
        if cam is None or not cam.any():
            return x
        idx = cam.mask.nonzero(as_tuple=True)[0]
        table = getattr(self.cams, which)[cam.frame[idx]]
        x = x.clone() if not x.is_contiguous() else x
        x[idx, :, ROPE_DIM:] = _project(x[idx, :, ROPE_DIM:], table)
        return x

    def _prepare_qkv(self, x, block, norm: bool = True):
        a = block.attn
        s = x.shape[0]
        q, k, v = a.qkv_proj(x).split(a.heads * a.head_dim, dim=-1)
        q = a.q_norm(q.view(s, a.heads, a.head_dim))
        k = a.k_norm(k.view(s, a.heads, a.head_dim))
        v = v.view(s, a.heads, a.head_dim)
        return q, k, v

    def _attend(self, q, k, v, qpos, kpos, qcam, kcam):
        """q [Sq,H,D]; k,v [Sk,H,D] raw.  RoPE, then camera PRoPE, then SDPA, then the output transform."""
        cq, sq = rope_cos_sin(self.inv_freq, qpos, q.dtype)
        ck, sk = rope_cos_sin(self.inv_freq, kpos, k.dtype)
        q = apply_rope(q, cq, sq)
        k = apply_rope(k, ck, sk)
        if (qcam is not None and qcam.any()) or (kcam is not None and kcam.any()):
            q = self._transform(q, qcam, "q")
            k = self._transform(k, kcam, "kv")
            v = self._transform(v.clone(), kcam, "kv")
        o = self.sdpa(q.permute(1, 0, 2)[None], k.permute(1, 0, 2)[None], v.permute(1, 0, 2)[None])
        y = o[0].permute(1, 0, 2).contiguous()
        if qcam is not None and qcam.any():
            idx = qcam.mask.nonzero(as_tuple=True)[0]
            y[idx, :, ROPE_DIM:] = _project(y[idx, :, ROPE_DIM:], self.cams.out[qcam.frame[idx]])
        return y

    def _kv_store(self, d, layer, k, v, key=None):
        k = k.detach().to(self.kv_device)
        v = v.detach().to(self.kv_device)
        if key is None:
            d[layer] = (k, v)
        else:
            d.setdefault(layer, {})[key] = (k, v)

    def _kv_get(self, pair):
        return pair[0].to(self.device, non_blocking=True), pair[1].to(self.device, non_blocking=True)

    # -- one forward over all blocks -------------------------------------------------------------
    def _run(self, h, mode, *, mod_index, adaln_set, positions, cam, chunk=None, text_len=0, anchor_rows=0,
             prefetch=None):
        """h: [S, hidden] packed rows.  mode: prefix | hand | noisy | commit."""
        model = self.model
        model.set_adaln(adaln_set)
        segs = [(0, h.shape[0], mod_index)]
        layout = self.layout
        positions = self._dev(positions)
        pending = {}
        last = len(model.blocks) - 1
        for i, block in enumerate(model.blocks):
            if prefetch is not None:
                prefetch(i, block)

            def attention(x, rope_freqs=None, transformer_options=None, _i=i, _b=block):
                q, k, v = self._prepare_qkv(x, _b)
                if mode == "prefix":
                    L = text_len
                    tp = positions[:L]
                    out_t = self._attend(q[:L], k[:L], v[:L], tp, tp, None, None)
                    ac = Cam(cam.frame[L:], cam.mask[L:])
                    out_a = self._attend(q[L:], k, v, positions[L:], positions, ac, cam)
                    out = torch.cat((out_t, out_a), 0)
                    self._kv_store(self.kv.prefix, _i, k, v)
                elif mode == "hand":
                    out = self._attend(q, k, v, positions, positions, cam, cam)
                    self._kv_store(self.kv.hands, _i, k, v, chunk)
                else:
                    keys, values, kpos, kcams = [], [], [], []
                    pk, pv = self._kv_get(self.kv.prefix[_i])
                    keys.append(pk); values.append(pv)
                    kpos.append(self._dev(self._prefix_positions)); kcams.append(self._prefix_cam)
                    hk, hv = self._kv_get(self.kv.hands[_i][chunk])
                    keys.append(hk); values.append(hv)
                    kpos.append(self._dev(layout.hand_positions(layout.chunk_length(chunk))))
                    kcams.append(self._cam_frames(chunk))
                    for j in sorted(j for j in self.kv.history.get(_i, {}) if j < chunk):
                        jk, jv = self._kv_get(self.kv.history[_i][j])
                        keys.append(jk); values.append(jv)
                        kpos.append(self._dev(layout.window_positions(chunk, j)))
                        kcams.append(self._cam_frames(j))
                    keys.append(k); values.append(v)
                    kpos.append(positions); kcams.append(cam)
                    out = self._attend(q, torch.cat(keys, 0), torch.cat(values, 0), positions, torch.cat(kpos, 0),
                                       cam, cat_cam(kcams))
                    if mode == "commit":
                        self._kv_store(self.kv.history, _i, k, v, chunk)
                return block.attn.out_proj(out.reshape(out.shape[0], -1))

            h = block(h, None, segs, None, transformer_options={}, attention=attention)
        return h

    # -- public calls ------------------------------------------------------------------------------
    @torch.no_grad()
    def prefix(self, text_embeds, tags, anchor_rows, prefetch=None):
        """text_embeds [L,5120]; tags [L] (0 video-like, 1 text); anchor_rows [A,96] fp32 (already noised)."""
        model, layout = self.model, self.layout
        L = text_embeds.shape[0]
        assert L == layout.text_len, "layout built for a different text length"
        h = model.embed_prefix(text_embeds.to(self.device), anchor_rows.to(self.device), self.dtype)
        # mod rows: unique (t, r) = [0.999 (anchor), 1.0 (text)] -> anchor row 0, text row 1; tag selects the modality
        A = anchor_rows.shape[0]
        idx = torch.cat((torch.ones(L, dtype=torch.long) * 3 + tags.long().cpu(), torch.zeros(A, dtype=torch.long)))
        positions = torch.cat((layout.text_positions(), layout.anchor_positions()), 0)
        self._prefix_positions = positions
        frame = torch.zeros(L + A, dtype=torch.long, device=self.device)
        mask = torch.cat((torch.zeros(L, dtype=torch.bool), torch.ones(A, dtype=torch.bool))).to(self.device)
        self._prefix_cam = Cam(frame, mask)
        self._run(h, "prefix", mod_index=idx.to(self.device), adaln_set=0, positions=positions,
                  cam=self._prefix_cam, text_len=L, anchor_rows=A, prefetch=prefetch)

    @torch.no_grad()
    def hand(self, index, hand_rows, prefetch=None):
        n = hand_rows.shape[0] // self.layout.rows
        h = self.model.embed_video(hand_rows.to(self.device), self.dtype)
        idx = torch.zeros(h.shape[0], dtype=torch.long, device=self.device)
        self._run(h, "hand", mod_index=idx, adaln_set=1, positions=self.layout.hand_positions(n),
                  cam=self._cam_frames(index), chunk=index, prefetch=prefetch)

    @torch.no_grad()
    def noisy(self, index, rows, step, t, r, prefetch=None):
        """One flow-map step: returns the raw head output (velocity in the data-ward convention), fp32."""
        n = rows.shape[0] // self.layout.rows
        h = self.model.embed_video(rows.to(self.device), self.dtype)
        idx = torch.zeros(h.shape[0], dtype=torch.long, device=self.device)
        pos = self.layout.window_positions(index, index)[: n * self.layout.rows]
        h = self._run(h, "noisy", mod_index=idx, adaln_set=2 + step, positions=pos,
                      cam=self._cam_frames(index), chunk=index, prefetch=prefetch)
        return self.model.final_head(h, t, r)

    @torch.no_grad()
    def commit(self, index, rows, prefetch=None):
        n = rows.shape[0] // self.layout.rows
        h = self.model.embed_video(rows.to(self.device), self.dtype)
        idx = torch.zeros(h.shape[0], dtype=torch.long, device=self.device)
        pos = self.layout.window_positions(index, index)[: n * self.layout.rows]
        self._run(h, "commit", mod_index=idx, adaln_set=1, positions=pos,
                  cam=self._cam_frames(index), chunk=index, prefetch=prefetch)


# --------------------------------------------------------------------------------------------- patchify
def patchify(latent: torch.Tensor) -> torch.Tensor:
    """[1,C,T,H,W] -> [T*(H/2)*(W/2), C*4]  (patch 1x2x2, channel-major, rows ordered t,h,w)."""
    b, c, t, h, w = latent.shape
    x = latent.reshape(b, c, t, 1, h // 2, 2, w // 2, 2)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * (h // 2) * (w // 2), c * 4)


def unpatchify(rows: torch.Tensor, t: int, h: int, w: int, c: int = 24) -> torch.Tensor:
    """rows [t*(h/2)*(w/2), c*4] -> [1,c,t,h,w] (h, w are the full latent dims)."""
    x = rows.reshape(-1, t, h // 2, w // 2, c, 1, 2, 2)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t, h, w)


def fast_sigmas(device=None, steps: int = FAST_STEPS):
    x = torch.linspace(1.0, 0.0, steps + 1, device=device)
    return 3.0 * x / (1.0 + 2.0 * x)


# --------------------------------------------------------------------------------------------- sampler loop
@torch.no_grad()
def generate(model, text_embeds, tags, anchor_latent, hand_latents, viewmats, *, seed=42, max_chunks=None,
             device=None, dtype=torch.bfloat16, kv_device=None, prefetch=None, progress=None, sdpa=None):
    """Run the whole Fast rollout.

    anchor_latent [24,1,H,W] and hand_latents [24,T,H,W] are normalised H3 latents (H,W = latent dims, even);
    viewmats [T,4,4] first-frame-relative w2c.  Returns normalised latents [1,24,T',H,W] (T' covers the chunks run).
    """
    device = device or text_embeds.device
    t_total, lat_h, lat_w = hand_latents.shape[1], hand_latents.shape[2], hand_latents.shape[3]
    if viewmats.shape[0] != t_total:
        raise ValueError(f"camera has {viewmats.shape[0]} latent frames, hand condition {t_total}")
    layout = Layout(text_embeds.shape[0], lat_h, lat_w, t_total)
    eng = HandEngine(model, layout, viewmats, device, dtype=dtype, kv_device=kv_device, sdpa=sdpa)
    gen = torch.Generator(device=device).manual_seed(int(seed))

    anchor = patchify(anchor_latent[None].to(device).float())
    noise = torch.randn((1,) + tuple(anchor.shape), device=device, generator=gen)[0]
    anchor = 0.999 * anchor + 0.001 * noise

    count = (t_total + CHUNK_LATENTS - 1) // CHUNK_LATENTS
    if max_chunks:
        count = min(count, int(max_chunks))
    eng.prefix(text_embeds, tags, anchor, prefetch=prefetch)
    sig = fast_sigmas(device)
    outputs = []
    try:
        for index in range(count):
            eng.kv.evict(index)
            n = layout.chunk_length(index)
            rows = n * layout.rows
            hand = patchify(hand_latents[:, index * CHUNK_LATENTS:index * CHUNK_LATENTS + n][None].to(device).float())
            eng.hand(index, hand, prefetch=prefetch)
            current = torch.randn((1, rows, 96), device=device, generator=gen)[0]
            for step, (s, e) in enumerate(zip(sig[:-1], sig[1:])):
                vel = eng.noisy(index, current, step, 1 - s, 1 - e, prefetch=prefetch)
                current = current + (s - e) * vel.float()
            outputs.append(unpatchify(current, n, lat_h, lat_w))
            if progress is not None:
                progress(index + 1, count)
            if index < count - 1:
                eng.commit(index, current, prefetch=prefetch)
    finally:
        eng.kv.clear()
    return torch.cat(outputs, dim=2)
