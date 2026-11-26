import os, sys
# CPU only: this test must never touch the GPU, so it can run while a generation does.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))

import comfy.options
comfy.options.enable_args_parsing()
sys.argv = [sys.argv[0], "--cpu"]

import torch
import comfy.patcher_extension as pe
from comfy.ldm.minimax.model import FRAME_RESCALE, PackedLayout
from mmh3tools.nodes_spatial_tiles import SpatialTiler
from mmh3tools.nodes_time_spacing import MMH3TimeSpacing, TimeSpacing, WRAPPER_KEY, spaced_layout

fails = []
def check(label, got, want):
    ok = got == want
    print(("  PASS  " if ok else "  FAIL  ") + label + ("" if ok else "  got=%s want=%s" % (got, want)))
    if not ok:
        fails.append(label)

def seg(layout, kind):
    return next((a, b) for a, b, k in layout.segments if k == kind)

def times(layout, kind):
    a, b = seg(layout, kind)
    return [round(t, 4) for t in layout.position_ids[a:b, 0].unique().tolist()]

# 12 text rows, a reference image, 6 video latents of 4x6, 10 audio latents,
# and a guide still with guide audio at pixel frame 12
REFS = [{"kind": "image", "latent_h": 4, "latent_w": 6}]
KEYS = [{"resolved_frame_index": 12, "latent": torch.zeros([1, 24, 1, 4, 6]),
         "audio_latent": torch.zeros([1, 32, 2, 3])}]
LAY = PackedLayout(12, 6, 4, 6, 10, keyframes=KEYS, refs=REFS)
ORIGIN = 13.0        # the text, then one reference image

print("1. the time axis scales about the clip's first frame")
before = LAY.position_ids.clone()
out = spaced_layout(LAY, 0.25, 1.0)
check("the source layout is not touched", bool((LAY.position_ids == before).all()), True)
check("the copy keeps the segments and signature",
      (out.segments, out.signature, out.seq_len), (LAY.segments, LAY.signature, LAY.seq_len))
check("video starts where it did", times(out, "video")[0], ORIGIN)
check("video steps are a quarter",
      times(out, "video"), [round(ORIGIN + (t - ORIGIN) * 0.25, 4) for t in times(LAY, "video")])
check("...so 1-4-4-4-4 frames reads as 1 frame a latent after the first",
      round(times(out, "video")[2] - times(out, "video")[1], 3), round(FRAME_RESCALE, 3))
check("the guide still moves with the video",
      times(out, "cond"), [round(ORIGIN + FRAME_RESCALE * 12 * 0.25, 4)])
check("audio is left alone at 1.0", times(out, "audio"), times(LAY, "audio"))
check("guide audio is left alone at 1.0", times(out, "cond_audio"), times(LAY, "cond_audio"))
for kind in ("text", "ref_img"):
    a, b = seg(LAY, kind)
    check("%s rows do not move" % kind,
          bool((out.position_ids[a:b] == LAY.position_ids[a:b]).all()), True)
check("h and w are untouched", bool((out.position_ids[:, 1:] == LAY.position_ids[:, 1:]).all()), True)

out = spaced_layout(LAY, 1.0, 2.0)
check("audio_spacing moves audio only",
      (times(out, "video"), times(out, "audio")[:3]),
      (times(LAY, "video"), [ORIGIN, ORIGIN + 2.0, ORIGIN + 4.0]))
check("...and the guide audio with it",
      times(out, "cond_audio")[0], round(ORIGIN + FRAME_RESCALE * 12 * 2.0, 4))
check("1.0 and 1.0 is the same positions",
      bool((spaced_layout(LAY, 1.0, 1.0).position_ids == LAY.position_ids).all()), True)

print("\n2. the wrapper hands the model a spaced layout")
seen = {}
def model(x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
    seen["payload"] = minimax_payload
    return x

X = [torch.zeros([1, 24, 6, 4, 6]), torch.zeros([1, 32, 2, 10])]
CTX = torch.zeros([1, 12, 8])
shared = {"layout": LAY, "keyframes": KEYS, "refs": REFS}
wrap = TimeSpacing(0.5, 0.5)
for _step in range(3):
    wrap(model, X, None, CTX, {}, minimax_payload=shared)
check("the prebuilt layout is reused, and not scaled again each step",
      times(seen["payload"]["layout"], "video"),
      [round(ORIGIN + (t - ORIGIN) * 0.5, 4) for t in times(LAY, "video")])
check("the run's own payload still holds the unscaled layout", shared["layout"] is LAY, True)
check("the rest of the payload passes through", seen["payload"]["refs"] is REFS, True)

wrap(model, X, None, CTX, {}, minimax_payload={"keyframes": KEYS, "refs": REFS})
check("no layout: one is built with the keyframes and references",
      seen["payload"]["layout"].segments, LAY.segments)
wrap(model, [torch.zeros([1, 24, 3, 4, 6]), X[1]], None, CTX, {}, minimax_payload=shared)
check("a layout for another shape is rebuilt, as core would",
      seen["payload"]["layout"].signature, (12, 3, 4, 6, 10))
wrap(model, [torch.zeros([1, 24, 6, 3, 5]), X[1]], None, CTX, {}, minimax_payload={})
check("an odd latent takes core's padded signature",
      seen["payload"]["layout"].signature, (12, 6, 4, 6, 10))

print("\n3. the node")
class Model:
    def __init__(self):
        self.wrappers = {}
    def clone(self):
        m = Model()
        m.wrappers = dict(self.wrappers)
        return m
    def add_wrapper_with_key(self, wtype, key, fn):
        self.wrappers[(wtype, key)] = fn

base = Model()
check("1.0 and 1.0 returns the model as it came",
      MMH3TimeSpacing.execute(base, 1.0, 1.0).result[0] is base, True)
patched = MMH3TimeSpacing.execute(base, 0.5, 1.0).result[0]
fn = patched.wrappers[(pe.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)]
check("otherwise a clone carries the wrapper",
      (patched is base, base.wrappers, fn.video_spacing, fn.audio_spacing), (False, {}, 0.5, 1.0))

print("\n4. after Spatial Tiles, each tile's layout is spaced")
tiler = SpatialTiler(2, 1, 0, "frame")
BIG = [torch.zeros([1, 24, 6, 4, 16]), torch.zeros([1, 32, 2, 10])]
calls = []
def tile_model(x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
    calls.append(minimax_payload["layout"])
    return x
tiler(lambda *a, **k: wrap(tile_model, *a, **k), BIG, None, CTX, {}, minimax_payload={})
plain = PackedLayout(12, 6, 4, 8, 10)
check("two tiles, both at half spacing",
      [times(c, "video") for c in calls],
      [[round(12.0 + (t - 12.0) * 0.5, 4) for t in times(plain, "video")]] * 2)

print("\n%d failed" % len(fails) if fails else "\nall passed")
sys.exit(1 if fails else 0)
