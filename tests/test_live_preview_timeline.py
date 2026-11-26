import os, sys, logging
# CPU only, so this can run while a generation holds the GPU.
# "-1", not "": on Windows an empty value UNSETS the variable and the GPU stays visible.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))
logging.basicConfig(level=logging.INFO, format="    %(message)s")

import comfy.options
comfy.options.enable_args_parsing()
sys.argv = [sys.argv[0], "--cpu"]

import torch
import comfy_extras.nodes_audio as nodes_audio
from mmh3tools import nodes_preview as npv
from mmh3tools.nodes_preview import PreviewSession, span_frames
from mmh3tools.nodes_windows import _plan, _audio_index_at

fails = []
def check(label, got, want):
    ok = got == want
    print(("  PASS  " if ok else "  FAIL  ") + label + "  got=%s want=%s" % (got, want))
    if not ok:
        fails.append(label)

SR, LPS, FPS = 4800, 40, 24


class FakeVAE:
    """Decodes a latent whose VALUE is its clip latent index into frames whose value
    is their clip frame index, so a timeline can be read back as a list of positions."""
    def __init__(self):
        self.calls = []

    def decode(self, lat):
        n = int(lat.shape[2])
        first = int(round(float(lat[0, 0, 0, 0, 0])))
        self.calls.append(n)
        f0, count = span_frames(0, first), span_frames(0, n)
        frames = torch.arange(f0, f0 + count, dtype=torch.float32) / 10000.0
        return frames.view(1, count, 1, 1, 1).expand(1, count, 8, 12, 3).clone()


class FakeAudioVAE:
    first_stage_model = object()


def fake_decode_audio(vae, latent):
    """One sample per 1/SR s, valued by its clip time in audio latents."""
    lat = latent["samples"]
    first, n = float(lat[0, 0, 0, 0]), int(lat.shape[-1])
    per = SR // LPS
    wave = first + torch.arange(n * per, dtype=torch.float32) / per
    return {"waveform": wave.view(1, 1, -1), "sample_rate": SR}

nodes_audio.vae_decode_audio = fake_decode_audio


def session(stride=1, cap=22, audio=False, max_frames=100000):
    s = PreviewSession({"node_id": "t", "vae": FakeVAE(), "stride": stride,
                        "max_decode_latents": cap, "max_frames": max_frames,
                        "audio_vae": FakeAudioVAE() if audio else None, "fps": FPS}, 1)
    s._send = lambda: None
    return s


def run(total_frames, chunk_frames, overlap_frames, **kw):
    """Feed a session the chunks the Looping Sampler would, and read the timeline back."""
    length, overlap, total_f, total_t, windows = _plan(
        total_frames, chunk_frames, overlap_frames, "standard_static")
    total_a = int(round(total_f / FPS * LPS))
    s = session(**kw)
    for i, w in enumerate(windows):
        v0, v1 = w.index_list[0], min(w.index_list[-1] + 1, total_t)
        video = torch.arange(v0, v1, dtype=torch.float32).view(1, 1, -1, 1, 1).expand(
            1, 24, v1 - v0, 4, 6).clone()
        a0, a1 = _audio_index_at(v0, total_t, total_a), _audio_index_at(v1, total_t, total_a)
        audio = torch.arange(a0, a1, dtype=torch.float32).view(1, 1, 1, -1).expand(
            1, 32, 2, a1 - a0).clone()
        s.chunk(i, video, v0, v1, audio)
    shown = [int(round(float(f[0, 0, 0]) * 10000)) for f in s.frames]
    return s, shown, total_f, (length, overlap, len(windows))


print("\n1. the reported case: 119-frame chunks, 34 overlap, chunk longer than the decode cap")
s, shown, total_f, plan = run(1688, 119, 34)
check("plan is 32-latent chunks carrying 7", plan[:2], (32, 7))
check("every clip frame exactly once, in order", shown, list(range(total_f)))
check("no slice exceeded the cap", max(s.vae.calls) <= 22, True)

print("\n2. a chunk shorter than the cap used to REPLAY its carry")
s, shown, total_f, plan = run(600, 73, 22)
check("plan carries latents", plan[1] > 0, True)
check("every clip frame exactly once, in order", shown, list(range(total_f)))

print("\n3. overlap 0 is planned as the 2-latent minimum, so chunks stay on the grid")
s, shown, total_f, plan = run(600, 136, 0)
check("plan carries 2 latents", plan[1], 2)
check("every clip frame exactly once, in order", shown, list(range(total_f)))

print("\n4. stride counts clip frames, so spacing is even across seams")
for stride in (2, 3, 5):
    s, shown, total_f, plan = run(1000, 119, 34, stride=stride)
    check("stride %d" % stride, shown, list(range(0, total_f, stride)))

print("\n5. a small cap still covers the whole chunk")
s, shown, total_f, plan = run(600, 119, 34, cap=7)
check("every clip frame exactly once, in order", shown, list(range(total_f)))
check("slices are grid-valid lengths", {n % 5 for n in s.vae.calls}, {2})

print("\n6. audio stays under the frames it belongs to")
for stride in (1, 3):
    s, shown, total_f, plan = run(600, 119, 34, stride=stride, audio=True)
    check("stride %d: one stride of sound per kept frame" % stride,
          int(s.audio.shape[0]), int(round(len(shown) * stride * SR / FPS)))
    # sample k of the timeline should be clip time k/SR, i.e. k/SR*LPS audio latents
    # A chunk's audio span is a ROUNDED number of latents, so each piece can come up
    # to one latent short and is zero-padded -- that was always so. What must hold is
    # that everything else sits at its own clip time: no replayed or skipped sound.
    k = torch.arange(s.audio.shape[0], dtype=torch.float32)
    off = (s.audio - k / SR * LPS).abs() > 1.0
    n_chunks = plan[2]
    check("stride %d: sound sits at its clip time, bar <=1 padded latent per chunk"
          % stride, int(off.sum()) <= n_chunks * (SR // LPS) * max(1, stride), True)
    check("stride %d: ...and the padding is silence, not other sound" % stride,
          bool((s.audio[off] == 0).all()), True)

print("\n7. max_frames still trims from the front, sound with it")
s, shown, total_f, plan = run(600, 119, 34, audio=True, max_frames=100)
check("last 100 frames kept", shown, list(range(total_f - 100, total_f)))
check("sound trimmed to match", int(s.audio.shape[0]), int(round(100 * SR / FPS)))

print("\n8. without a VAE the strided latent strip is unchanged")
s = session()
s.vae = None
npv_to_rgb = npv._to_rgb
npv._to_rgb = lambda v: torch.zeros(int(v.shape[-3]), 8, 12, 3)
try:
    frames, skip, end = s._chunk_frames(torch.zeros(1, 24, 12, 4, 6), 0)
finally:
    npv._to_rgb = npv_to_rgb
check("one image per latent, as before", (len(frames), skip), (12, 0))

print("\n" + ("ALL PASS" if not fails else "FAILURES: %s" % fails))
sys.exit(1 if fails else 0)
