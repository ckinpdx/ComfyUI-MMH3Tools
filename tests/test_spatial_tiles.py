import os, sys, logging
# CPU only: this test must never touch the GPU, so it can run while a generation does.
# "-1", not "": on Windows an empty value UNSETS the variable and the GPU stays visible.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))
logging.basicConfig(level=logging.INFO, format="    %(message)s")

# ...and ComfyUI has to be told it is in CPU mode, or it refuses to import without a GPU
import comfy.options
comfy.options.enable_args_parsing()
sys.argv = [sys.argv[0], "--cpu"]

import torch
import comfy.patcher_extension as pe
import comfy.ldm.minimax.model as mm
from mmh3tools import nodes_spatial_tiles as st
from mmh3tools.nodes_spatial_tiles import (
    MMH3SpatialTiles, SpatialTiler, axis_weights, frame_layout, plan_axis, plan_tiles,
    tile_size)

fails = []
def check(label, got, want):
    ok = got == want
    print(("  PASS  " if ok else "  FAIL  ") + label + "  got=%s want=%s" % (got, want))
    if not ok:
        fails.append(label)

check("the GPU is hidden from this test", torch.cuda.is_available(), False)

print("\n1. axis plan: equal even tiles that cover the axis with at least the overlap")
for total, tile, ov in ((120, 60, 8), (160, 80, 8), (120, 64, 8), (66, 60, 8), (154, 80, 16),
                        (48, 32, 0), (120, 60, 0), (30, 16, 14)):
    starts, size = plan_axis(total, tile, ov)
    covered = set()
    for s in starts:
        covered.update(range(s, s + size))
    gaps = [starts[i] + size - starts[i + 1] for i in range(len(starts) - 1)]
    check("%d/%d/%d covers every latent" % (total, tile, ov), covered == set(range(total)), True)
    check("   starts even, in range, last on the edge",
          (all(s % 2 == 0 for s in starts), starts[0], starts[-1] + size), (True, 0, total))
    check("   overlap >= asked", all(g >= ov for g in gaps), True)
check("a tile at least as big as the axis is one tile", plan_axis(64, 64, 8), ([0], 64))
check("...and so is a bigger one", plan_axis(64, 200, 8), ([0], 64))

print("\n2. blend weights: positive everywhere, ramps only where there is a neighbour")
starts, size = plan_axis(120, 60, 8)
ws = axis_weights(starts, size, 120)
check("all positive", all(bool((w > 0).all()) for w in ws), True)
check("no ramp on the frame's first edge", float(ws[0][0]), 1.0)
check("no ramp on the frame's last edge", float(ws[-1][-1]), 1.0)
check("ramp into the neighbour", bool(ws[0][-1] < 1.0) and bool(ws[1][0] < 1.0), True)
tiles, (th, tw) = plan_tiles(120, 160, 60, 80, 8)
total = torch.zeros(120, 160)
for h0, w0, w in tiles:
    total[h0:h0 + th, w0:w0 + tw] += w
check("summed weight never zero", bool((total > 0).all()), True)


class Recorder:
    """Stands in for the model: a per-position linear map, so a correct blend of
    tiles reproduces the untiled answer exactly."""
    def __init__(self):
        self.calls = []

    def __call__(self, x, timestep, context, transformer_options={}, minimax_payload=None,
                 denoise_mask=None, audio_denoise_mask=None, **kwargs):
        self.calls.append({"v": tuple(x[0].shape), "payload": minimax_payload,
                           "mask": None if denoise_mask is None else denoise_mask.clone(),
                           "amask": audio_denoise_mask, "kw": kwargs})
        return [x[0] * 2.0 + 1.0, x[1] * 3.0]

def run(tiler, v, a, payload=None, mask=None, amask=None, ctx_len=6, **kw):
    rec = Recorder()
    ex = pe.WrapperExecutor.new_class_executor(rec, None, [tiler])
    out = ex.execute([v, a], torch.tensor([500.0]), torch.zeros(1, ctx_len, 8), {},
                     minimax_payload=payload, denoise_mask=mask, audio_denoise_mask=amask, **kw)
    return out, rec

T, H, W = 7, 24, 32
v = torch.randn(1, 24, T, H, W)
a = torch.randn(1, 32, 2, 50)

print("\n3. tiled output equals the untiled output for a position-wise model")
out, rec = run(SpatialTiler(2, 2, 4, "tile"), v, a)
check("2 x 2 is four passes", len(rec.calls), 4)
check("every tile is the same even shape",
      {c["v"] for c in rec.calls}, {(1, 24, T, 14, 18)})
out3, rec3 = run(SpatialTiler(3, 1, 4, "tile"), v, a)
check("3 across, 1 down: three full-height tiles",
      [c["v"][3:] for c in rec3.calls], [(24, 14)] * 3)
check("...still reassembled", bool(torch.allclose(out3[0], v * 2.0 + 1.0, atol=1e-5)), True)
check("video reassembled", bool(torch.allclose(out[0], v * 2.0 + 1.0, atol=1e-5)), True)
check("audio averaged back to one prediction", bool(torch.allclose(out[1], a * 3.0, atol=1e-5)), True)
check("output shapes", (tuple(out[0].shape), tuple(out[1].shape)), (tuple(v.shape), tuple(a.shape)))

print("\n4. the mask, keyframes and extra kwargs follow the tile; references do not")
mask = torch.rand(1, 1, T, H, W)
amask = torch.rand(1, 1, 2, 50)
kf_lat = torch.randn(1, 24, 2, H, W)
ref_lat = torch.randn(1, 24, 1, 10, 14)
payload = {"keyframes": [{"resolved_frame_index": 0, "latent": kf_lat},
                         {"resolved_frame_index": 3, "audio_latent": torch.zeros(1, 32, 2, 4)}],
           "refs": [{"kind": "image", "latent_h": 10, "latent_w": 14, "latent": ref_lat}],
           "cond_video_latents": [kf_lat, ref_lat], "cond_audio_latents": ["A"],
           "layout": "STALE", "seed": 5, "audio_scale": 1.0}
tiles, (th, tw) = plan_tiles(H, W, tile_size(H, 2, 4), tile_size(W, 2, 4), 4)
out, rec = run(SpatialTiler(2, 2, 4, "tile"), v, a, payload, mask, amask, extra="kept")
ok_mask = ok_kf = ok_ref = True
for (h0, w0, _w), c in zip(tiles, rec.calls):
    ok_mask &= bool(torch.equal(c["mask"], mask[..., h0:h0 + th, w0:w0 + tw]))
    p = c["payload"]
    ok_kf &= bool(torch.equal(p["keyframes"][0]["latent"], kf_lat[..., h0:h0 + th, w0:w0 + tw]))
    ok_kf &= bool(torch.equal(p["cond_video_latents"][0], kf_lat[..., h0:h0 + th, w0:w0 + tw]))
    ok_ref &= p["cond_video_latents"][1] is ref_lat and p["refs"] is payload["refs"]
check("video mask cropped per tile", ok_mask, True)
check("keyframe latents cropped per tile, in both places", ok_kf, True)
check("reference latents untouched", ok_ref, True)
check("audio mask passed whole", all(c["amask"] is amask for c in rec.calls), True)
check("audio keyframe kept", all("audio_latent" in c["payload"]["keyframes"][1] for c in rec.calls), True)
check("stale full-frame layout dropped in 'tile' mode",
      any("layout" in c["payload"] for c in rec.calls), False)
check("other payload keys and kwargs survive",
      all(c["payload"]["seed"] == 5 and c["kw"] == {"extra": "kept"} for c in rec.calls), True)
check("the caller's payload is not mutated",
      (payload["layout"], payload["keyframes"][0]["latent"] is kf_lat), ("STALE", True))

print("\n5. positions='frame': each tile's rows sit where they do in the full frame")
kfs = [{"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 2, H, W)}]
refs = [{"kind": "image", "latent_h": 10, "latent_w": 14, "latent": ref_lat}]
full = mm.PackedLayout(6, T, H, W, 50, keyframes=kfs, refs=refs)
def seg(layout, kind):
    a_, b_, _ = next(s for s in layout.segments if s[2] == kind)
    return layout.position_ids[a_:b_]
full_video = seg(full, "video").reshape(T, H // 2, W // 2, 3)
full_cond = seg(full, "cond").reshape(2, H // 2, W // 2, 3)
ok_v = ok_c = ok_a = ok_ref = ok_sig = True
for h0, w0, _w in tiles:
    cut = [{"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 2, th, tw)}]
    lay = frame_layout({"keyframes": cut, "refs": refs}, 6, T, 50, h0, w0, th, tw, H, W)
    want_v = full_video[:, h0 // 2:(h0 + th) // 2, w0 // 2:(w0 + tw) // 2].reshape(-1, 3)
    want_c = full_cond[:, h0 // 2:(h0 + th) // 2, w0 // 2:(w0 + tw) // 2].reshape(-1, 3)
    ok_v &= bool(torch.equal(seg(lay, "video"), want_v))
    ok_c &= bool(torch.equal(seg(lay, "cond"), want_c))
    ok_a &= bool(torch.equal(seg(lay, "audio"), seg(full, "audio")))
    ok_ref &= bool(torch.equal(seg(lay, "ref_img"), seg(full, "ref_img")))
    ok_sig &= lay.signature == (6, T, th, tw, 50) and lay.seq_len == lay.position_ids.shape[0]
check("target video rows match the full frame's (t, h, w)", ok_v, True)
check("keyframe rows match too", ok_c, True)
check("target audio rows are identical to the full frame's", ok_a, True)
check("reference rows keep their own grid", ok_ref, True)
check("signature is the tile's, so the model accepts it without rebuilding", ok_sig, True)
whole = frame_layout({"keyframes": kfs, "refs": refs}, 6, T, 50, 0, 0, H, W, H, W)
check("a tile covering the frame is exactly the plain layout",
      bool(torch.equal(whole.position_ids, full.position_ids)), True)
plain_tile = mm.PackedLayout(6, T, th, tw, 50)
moved = frame_layout({}, 6, T, 50, tiles[-1][0], tiles[-1][1], th, tw, H, W)
check("...and a real tile differs from its bare layout",
      bool(torch.equal(moved.position_ids, plain_tile.position_ids)), False)

print("\n6. positions='frame' hands the model a prebuilt layout per tile")
out, rec = run(SpatialTiler(2, 2, 4, "frame"), v, a, {"audio_scale": 1.0})
check("layout present and tile-shaped on every pass",
      all(c["payload"]["layout"].signature == (6, T, 14, 18, 50) for c in rec.calls), True)
check("still reassembles exactly", bool(torch.allclose(out[0], v * 2.0 + 1.0, atol=1e-5)), True)

print("\n7. calls that should not be tiled pass straight through, once")
out, rec = run(SpatialTiler(1, 1, 4, "frame"), v, a, {"layout": "KEEP"})
check("1 x 1 tiles: one pass, payload untouched",
      (len(rec.calls), rec.calls[0]["payload"]["layout"]), (1, "KEEP"))
out, rec = run(SpatialTiler(2, 2, 4, "frame"), torch.randn(1, 24, T, 23, 32), a)
check("odd latent height: one pass", len(rec.calls), 1)
rec = Recorder()
ex = pe.WrapperExecutor.new_class_executor(lambda x, *a_, **k: x * 2, None,
                                           [SpatialTiler(2, 2, 4, "frame")])
img = torch.randn(1, 24, 1, H, W)
check("a bare tensor (the image model) is left alone",
      bool(torch.equal(ex.execute(img, torch.tensor([1.0]), torch.zeros(1, 2, 8), {}), img * 2)), True)

print("\n8. the node: tile counts and a pixel overlap, on a clone")
class FakeModel:
    def __init__(self):
        self.added = []
    def clone(self):
        c = FakeModel(); c.parent = self; return c
    def add_wrapper_with_key(self, slot, key, wrapper):
        self.added.append((slot, key, wrapper))
src = FakeModel()
patched = MMH3SpatialTiles.execute(src, 2, 3, 256, "frame").result[0]
slot, key, tiler = patched.added[0]
check("original model untouched", (src.added, patched.parent is src), ([], True))
check("registered as a diffusion-model wrapper",
      (slot, key), (pe.WrappersMP.DIFFUSION_MODEL, st.WRAPPER_KEY))
check("2 across, 3 down, 256 px overlap -> 16 latents",
      (tiler.tiles_x, tiler.tiles_y, tiler.overlap, tiler.positions), (2, 3, 16, "frame"))
odd = MMH3SpatialTiles.execute(src, 2, 2, 144, "tile").result[0].added[0][2]
check("an overlap off the 32 px grid rounds down to it", odd.overlap, 8)
for total, count, ov, want in ((120, 2, 16, 68), (160, 2, 16, 88), (120, 3, 16, 52),
                               (120, 1, 16, 120), (66, 2, 16, 42), (24, 2, 4, 14)):
    size = tile_size(total, count, ov)
    starts, _ = plan_axis(total, size, ov)
    check("%d latents in %d tiles, overlap %d -> size %d, %d tiles"
          % (total, count, ov, want, count), (size, len(starts)), (want, count))
out, rec = run(SpatialTiler(2, 2, 400, "tile"), v, a)
check("an overlap wider than half the frame is clamped, not fatal",
      (len(rec.calls), bool(torch.allclose(out[0], v * 2.0 + 1.0, atol=1e-5))), (4, True))
for label, args in (("unknown positions mode", (2, 2, 64, "nope")),):
    try:
        MMH3SpatialTiles.execute(src, *args)
        check("refuses " + label, False, True)
    except ValueError:
        check("refuses " + label, True, True)

print("\n9. the real H3 model class, tiny and on CPU, runs through the wrapper")
try:
    import comfy.ops
    torch.manual_seed(0)
    net = mm.MiniMaxH3Model(
        hidden_size=128, num_layers=2, token_refiner_num_layers=1, num_attention_heads=1,
        attention_head_dim=128, ffn_hidden_size=256, text_dim=64, timestep_input_dim=64,
        time_embed_hidden_size=128, time_embed_dim=64, dtype=torch.float32, device="cpu",
        operations=comfy.ops.manual_cast)
    for p in net.parameters():
        p.requires_grad_(False)              # the in-place RoPE op is inference-only
        torch.nn.init.normal_(p, 0.0, 0.05)
    net.rope.inv_freq.copy_(1.0 / (10000 ** (torch.arange(16) / 16.0)))
    for name, buf in net.named_buffers():
        if not bool(torch.isfinite(buf).all()) or "inv_freq" not in name and buf.is_floating_point():
            torch.nn.init.normal_(buf, 0.0, 0.05)
    net.rope.inv_freq.copy_(1.0 / (10000 ** (torch.arange(16) / 16.0)))
    built = True
except Exception as e:                       # report it, never count it as a pass
    built = False
    print("  SKIP  could not build a tiny MiniMaxH3Model here: %s: %s" % (type(e).__name__, e))

if built:
    def forward(tiler, vv, aa, mask=None):
        topts = {}
        if tiler is not None:
            topts["wrappers"] = {pe.WrappersMP.DIFFUSION_MODEL: {st.WRAPPER_KEY: [tiler]}}
        with torch.inference_mode():
            out = net.forward([vv.clone(), aa.clone()], torch.tensor([600.0]),
                              torch.randn(1, 5, 128, generator=torch.Generator().manual_seed(1)),
                              transformer_options=topts, minimax_payload={"audio_scale": 1.0},
                              denoise_mask=mask)
        return out, topts
    vv = torch.randn(1, 24, 2, 16, 24)
    aa = torch.randn(1, 32, 2, 8)
    base, _ = forward(None, vv, aa)
    same, _ = forward(SpatialTiler(1, 1, 4, "frame"), vv, aa)
    check("1 x 1 tiles gives the untiled result exactly",
          bool(torch.equal(same[0], base[0]) and torch.equal(same[1], base[1])), True)
    by_mode = {}
    for mode in ("frame", "tile"):
        seen = []
        real = mm.MiniMaxH3Model._run_blocks
        def spy(self, h, t_emb, mod_segments, layout, topts, _real=real):
            seen.append((layout.signature, int(h.shape[0])))
            return _real(self, h, t_emb, mod_segments, layout, topts)
        mm.MiniMaxH3Model._run_blocks = spy
        try:
            out, _ = forward(SpatialTiler(2, 2, 4, mode), vv, aa,
                             mask=torch.ones(1, 1, 2, 16, 24))
        finally:
            mm.MiniMaxH3Model._run_blocks = real
        check("%s: shapes preserved" % mode,
              (tuple(out[0].shape), tuple(out[1].shape)), (tuple(vv.shape), tuple(aa.shape)))
        check("%s: finite" % mode,
              bool(torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()), True)
        check("%s: the model saw only tile-sized sequences" % mode,
              {s for s, _n in seen}, {(5, 2, 10, 14, 8)})
        check("%s: and fewer rows per pass than the whole frame" % mode,
              max(n for _s, n in seen) < 5 + 16 + 2 * 8 * 12, True)
        check("%s: differs from untiled (the tiles really were separate passes)" % mode,
              bool(torch.allclose(out[0], base[0])), False)
        by_mode[mode] = out[0]
    check("the two position modes give different results (the positions reach the model)",
          bool(torch.allclose(by_mode["frame"], by_mode["tile"])), False)

print("\n" + ("ALL PASS" if not fails else "FAILURES: %s" % fails))
sys.exit(1 if fails else 0)
