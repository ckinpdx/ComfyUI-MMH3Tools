"""Splitting each frame spatially, so a large frame does not have to fit in one pass.

Everything else in this pack that works "in parts" splits along TIME: the Looping
Sampler's chunks, the context windows. None of it bounds the cost of a single latent
frame, and that is what grows when you upscale -- H3 makes one token per 2x2 latent
patch, so 2560x1920 is 4800 tokens a latent frame against 768 at 768x1024, and a
37-latent chunk is ~178k tokens at a hidden width of 5376.

This patches the diffusion model so that EVERY model call is evaluated tile by tile:
the video latent is cut into overlapping tiles, each tile runs through the model on
its own, and the predictions are blended back with feathered weights. Because the
blend happens per call, not after sampling, the tiles are re-reconciled at every
step and cannot drift apart into seams. Samplers, guiders and the Looping Sampler
see an ordinary model.

WHAT A TILE IS TO THE MODEL. H3's positions are area-normalised: `_frame_grid` maps
any frame onto the same coordinate span whatever its resolution. Handed a bare tile,
the model therefore sees a complete, smaller picture. `positions="frame"` instead
gives each tile the coordinates it actually occupies in the full frame, so the model
is told it is looking at a window; `positions="tile"` leaves it believing the tile is
the whole picture, which is the classic tiled-upscale behaviour. Which one holds up
at a given denoise is an empirical question -- that is why it is a switch.

AUDIO has no spatial axis. Every tile pass carries the whole audio stream and
predicts it, and the predictions are averaged.

COST. n tiles is n model passes per call. This trades time for memory.
"""

import logging
import math

import torch

import comfy.patcher_extension
from comfy_api.latest import io

from .common import VAE_SPATIAL

WRAPPER_KEY = "mmh3_spatial_tiles"
POSITIONS = ["frame", "tile"]
PATCH = 2            # the DiT's spatial patch, in latents


def plan_axis(total, tile, overlap):
    """Tile starts along one axis, in latents. Returns (starts, size).

    Every tile is the SAME size -- a short last tile would be a different picture
    shape to the model -- so the tiles are spread evenly and the real overlap ends up
    at least the one asked for. Starts and size are even, to stay on the 2x2 patch.
    """
    total, tile, overlap = int(total), int(tile), int(overlap)
    if tile >= total:
        return [0], total
    step = max(PATCH, tile - overlap)
    n = max(2, math.ceil((total - overlap) / step))
    span = total - tile
    starts = sorted({(round(i * span / (n - 1)) // PATCH) * PATCH for i in range(n)})
    starts[-1] = span                     # the last tile always ends on the frame edge
    return starts, tile


def tile_size(total, count, overlap):
    """The tile size, in latents, that covers `total` with `count` equal tiles.

    Tiles are sized from the frame, not the other way round, so the same setting works
    at any resolution: count tiles, each overlapping its neighbour by `overlap`. Even,
    to stay on the 2x2 patch, and never larger than the axis.
    """
    total, count, overlap = int(total), max(1, int(count)), max(0, int(overlap))
    if count == 1:
        return total
    size = math.ceil((total + (count - 1) * overlap) / count)
    size += size % PATCH
    return min(total, max(size, overlap + PATCH))


def axis_weights(starts, size, total):
    """One 1D blend weight per tile: 1 inside, a linear ramp across each overlap.

    Frame edges get no ramp -- there is no neighbour to hand over to. The ramps of two
    neighbours are not forced to sum to 1; the caller divides by the summed weight.
    """
    out = []
    for i, s in enumerate(starts):
        w = torch.ones(size, dtype=torch.float32)
        if i > 0:
            ov = starts[i - 1] + size - s
            if ov > 0:
                w[:ov] = torch.arange(1, ov + 1, dtype=torch.float32) / (ov + 1)
        if i + 1 < len(starts):
            ov = s + size - starts[i + 1]
            if ov > 0:
                w[size - ov:] = torch.arange(ov, 0, -1, dtype=torch.float32) / (ov + 1)
        out.append(w)
    return out


def plan_tiles(lat_h, lat_w, tile_h, tile_w, overlap):
    """[(h0, w0, weight[th, tw])], (th, tw) for a lat_h x lat_w latent frame."""
    hs, th = plan_axis(lat_h, tile_h, overlap)
    ws, tw = plan_axis(lat_w, tile_w, overlap)
    wh, ww = axis_weights(hs, th, lat_h), axis_weights(ws, tw, lat_w)
    tiles = [(h0, w0, torch.outer(wh[i], ww[j]))
             for i, h0 in enumerate(hs) for j, w0 in enumerate(ws)]
    return tiles, (th, tw)


def frame_layout(payload, text_len, latent_t, audio_t, h0, w0, th, tw, lat_h, lat_w):
    """A PackedLayout for one tile whose rows sit where they do in the FULL frame.

    Built as the tile's own layout -- so segment order, references and keyframe
    anchoring are exactly core's -- and then the (h, w) of every target and keyframe
    row is overwritten with the full frame's grid, cropped to the tile. The target
    audio rows are pinned to the frame's w extremes, so those move to the full
    frame's too. Reference rows keep their own grids: a reference is its own picture.
    """
    import comfy.ldm.minimax.model as mm

    grid = getattr(mm, "_frame_grid", None)
    if grid is None:
        raise RuntimeError(
            "MMH3SpatialTiles: this ComfyUI's comfy.ldm.minimax.model has no "
            "_frame_grid, so positions='frame' cannot place a tile. Use "
            "positions='tile'.")
    lay = mm.PackedLayout(text_len, latent_t, th, tw, audio_t,
                          keyframes=payload.get("keyframes"), refs=payload.get("refs"))
    full, full_w = grid(lat_h, lat_w)
    _tile, tile_w = grid(th, tw)
    crop = full.reshape(lat_h // PATCH, lat_w // PATCH, 2)[
        h0 // PATCH:(h0 + th) // PATCH, w0 // PATCH:(w0 + tw) // PATCH].reshape(-1, 2)
    rows = crop.shape[0]
    lo, hi = float(tile_w[0]), float(tile_w[-1])
    pos = lay.position_ids
    for a, b, kind in lay.segments:
        if kind in ("video", "cond"):
            pos[a:b, 1:] = crop.repeat((b - a) // rows, 1)
        elif kind in ("audio", "cond_audio"):
            w = pos[a:b, 2]
            pos[a:b, 2] = torch.where(w == lo, full_w[0],
                                      torch.where(w == hi, full_w[-1], w))
    return lay


def _crop(t, h0, w0, th, tw, lat_h, lat_w):
    """Crop a tensor shaped like the video frame; anything else passes through."""
    if t is None or not hasattr(t, "shape") or t.ndim < 2:
        return t
    if tuple(t.shape[-2:]) != (lat_h, lat_w):
        return t
    return t[..., h0:h0 + th, w0:w0 + tw]


class SpatialTiler:
    """The DIFFUSION_MODEL wrapper. One instance per patched model."""

    def __init__(self, tiles_x, tiles_y, overlap, positions):
        self.tiles_x, self.tiles_y = max(1, int(tiles_x)), max(1, int(tiles_y))
        self.overlap = max(0, int(overlap))          # latents
        self.positions = positions
        self._logged = set()

    def _log_once(self, key, msg, *args, warn=False):
        if key in self._logged:
            return
        self._logged.add(key)
        (logging.warning if warn else logging.info)("[MMH3SpatialTiles] " + msg, *args)

    def _tile_payload(self, payload, text_len, latent_t, audio_t,
                      h0, w0, th, tw, lat_h, lat_w):
        out = {k: v for k, v in payload.items() if k != "layout"}
        keyframes = payload.get("keyframes")
        if keyframes:
            # keyframe rows share the TARGET grid, so they are cut with the target;
            # `cond_video_latents` is those same latents in layout order, then refs
            cut = []
            for kf in keyframes:
                lat = kf.get("latent")
                if lat is not None:
                    kf = dict(kf)
                    kf["latent"] = _crop(lat, h0, w0, th, tw, lat_h, lat_w)
                cut.append(kf)
            refs = payload.get("refs") or []
            out["keyframes"] = cut
            out["cond_video_latents"] = (
                [kf["latent"] for kf in cut if kf.get("latent") is not None]
                + [r["latent"] for r in refs if "latent" in r])
        if self.positions == "frame":
            out["layout"] = frame_layout(out, text_len, latent_t, audio_t,
                                         h0, w0, th, tw, lat_h, lat_w)
        return out

    def __call__(self, executor, x, timestep, context, transformer_options={},
                 minimax_payload=None, denoise_mask=None, audio_denoise_mask=None,
                 **kwargs):
        def whole():
            return executor(x, timestep, context, transformer_options,
                            minimax_payload=minimax_payload, denoise_mask=denoise_mask,
                            audio_denoise_mask=audio_denoise_mask, **kwargs)

        if not isinstance(x, (list, tuple)) or len(x) != 2 or x[0].ndim != 5:
            self._log_once("shape", "this model call is not an H3 video + audio pair; "
                                    "left untiled", warn=True)
            return whole()
        video, audio = x[0], x[1]
        latent_t, lat_h, lat_w = (int(s) for s in video.shape[2:])
        if lat_h % PATCH or lat_w % PATCH:
            self._log_once(("odd", lat_h, lat_w),
                           "latent %dx%d is not a multiple of the 2x2 patch; left "
                           "untiled", lat_w, lat_h, warn=True)
            return whole()

        # an overlap wider than half the frame cannot be honoured by two tiles
        overlap = min(self.overlap, (min(lat_h, lat_w) // 2 // PATCH) * PATCH)
        tiles, (th, tw) = plan_tiles(
            lat_h, lat_w, tile_size(lat_h, self.tiles_y, overlap),
            tile_size(lat_w, self.tiles_x, overlap), overlap)
        if len(tiles) == 1:
            self._log_once(("fits", lat_h, lat_w),
                           "%dx%d px is a single tile at these settings; left untiled",
                           lat_w * VAE_SPATIAL, lat_h * VAE_SPATIAL)
            return whole()
        self._log_once(("plan", lat_h, lat_w),
                       "%dx%d px -> %d tiles of %dx%d px (%d tokens a latent frame "
                       "instead of %d), positions=%s; %d model passes per call",
                       lat_w * VAE_SPATIAL, lat_h * VAE_SPATIAL, len(tiles),
                       tw * VAE_SPATIAL, th * VAE_SPATIAL,
                       (th // PATCH) * (tw // PATCH),
                       (lat_h // PATCH) * (lat_w // PATCH), self.positions, len(tiles))

        payload = minimax_payload or {}
        text_len, audio_t = int(context.shape[1]), int(audio.shape[-1])
        acc_v = torch.zeros_like(video)
        acc_w = torch.zeros([1, 1, 1, lat_h, lat_w], dtype=video.dtype, device=video.device)
        acc_a = torch.zeros_like(audio)
        for h0, w0, weight in tiles:
            out = executor(
                [video[:, :, :, h0:h0 + th, w0:w0 + tw], audio],
                timestep, context, transformer_options,
                minimax_payload=self._tile_payload(payload, text_len, latent_t, audio_t,
                                                   h0, w0, th, tw, lat_h, lat_w),
                denoise_mask=_crop(denoise_mask, h0, w0, th, tw, lat_h, lat_w),
                audio_denoise_mask=audio_denoise_mask, **kwargs)
            weight = weight.to(device=video.device, dtype=video.dtype)
            acc_v[:, :, :, h0:h0 + th, w0:w0 + tw] += out[0] * weight
            acc_w[:, :, :, h0:h0 + th, w0:w0 + tw] += weight
            acc_a += out[1]
            del out
        return [acc_v / acc_w, acc_a / len(tiles)]


class MMH3SpatialTiles(io.ComfyNode):
    """Patch an H3 model to evaluate every call in overlapping spatial tiles."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3SpatialTiles",
            display_name="MiniMax H3 Spatial Tiles",
            category="MMH3Tools/model",
            description=(
                "Run the H3 model on overlapping spatial tiles of each frame and blend "
                "the results at every step, so a frame too large for VRAM is never "
                "evaluated whole. Wire it between the model loader and the guider; the "
                "sampler and the Looping Sampler need no change.\n\n"
                "The Looping Sampler and context windows split TIME. This splits "
                "SPACE: token count per pass falls with the tile's area, and it "
                "combines with either.\n\n"
                "Cost: one model pass per tile, per call. A 2x2 split is four times "
                "the passes. 1 x 1 leaves the model untiled.\n\n"
                "Audio has no spatial axis; each tile predicts it and the predictions "
                "are averaged."
            ),
            inputs=[
                io.Model.Input("model", tooltip="H3 video model."),
                io.Int.Input(
                    "horizontal_tiles", default=2, min=1, max=8, step=1,
                    tooltip="How many tiles across. The tile width is worked out from "
                            "the frame at run time, so this needs no change when the "
                            "resolution does. 1 leaves the width whole."),
                io.Int.Input(
                    "vertical_tiles", default=2, min=1, max=8, step=1,
                    tooltip="How many tiles down. 1 leaves the height whole; 1 and 1 "
                            "turns the node off."),
                io.Int.Input(
                    "overlap", default=256, min=0, max=2048, step=32,
                    tooltip="Overlap between neighbouring tiles, in pixels. Predictions "
                            "are cross-faded across it. More overlap hides seams better "
                            "and makes each tile bigger. LTX's per-step tiled "
                            "sampler reports a visible grid below 50% of the tile; "
                            "whether H3 needs as much is untested."),
                io.Combo.Input(
                    "positions", options=POSITIONS, default="frame",
                    tooltip="What the model is told a tile is.\n\n"
                            "'frame' gives each tile the coordinates it occupies in the "
                            "full frame: the model knows it is looking at a window.\n\n"
                            "'tile' gives it none, so each tile reads as a complete "
                            "smaller picture -- the classic tiled-upscale behaviour, "
                            "which tends to repeat content at high denoise."),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, horizontal_tiles, vertical_tiles, overlap,
                positions="frame") -> io.NodeOutput:
        ov = (int(overlap) // VAE_SPATIAL // PATCH) * PATCH
        if positions not in POSITIONS:
            raise ValueError("MMH3SpatialTiles: positions must be one of %s" % POSITIONS)

        patched = model.clone()
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY,
            SpatialTiler(horizontal_tiles, vertical_tiles, ov, positions))
        logging.info("[MMH3SpatialTiles] %d x %d tiles, overlap >= %d px, positions=%s",
                     int(horizontal_tiles), int(vertical_tiles), ov * VAE_SPATIAL, positions)
        return io.NodeOutput(patched)
