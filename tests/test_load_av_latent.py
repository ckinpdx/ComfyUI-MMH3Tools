import os, sys, logging, tempfile
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))
logging.basicConfig(level=logging.INFO, format="    %(message)s")

import torch
from safetensors.torch import save_file
from comfy.nested_tensor import NestedTensor
from mmh3tools import nodes_latentio
from mmh3tools.nodes_latentio import MMH3LoadAVLatent, read_av_file
from mmh3tools.common import frames_to_audio_t, latents_to_frames

H, W = 4, 3
TMP = tempfile.mkdtemp()

fails = []
def check(label, got, want):
    ok = got == want
    print(("  PASS  " if ok else "  FAIL  ") + label + "  got=%s want=%s" % (got, want))
    if not ok:
        fails.append(label)

def write(name, tensors, fmt=None):
    path = os.path.join(TMP, name)
    save_file(tensors, path, metadata={"format": fmt} if fmt else None)
    return path

def run(path):
    """Execute the node against a file outside input/."""
    MMH3LoadAVLatent._path = classmethod(lambda cls, latent: path)
    return MMH3LoadAVLatent.execute(os.path.basename(path)).result

def av(t_lat, audio_t=None):
    at = frames_to_audio_t(latents_to_frames(t_lat)) if audio_t is None else audio_t
    return torch.randn([1, 24, t_lat, H, W]), torch.randn([1, 32, 2, at])

print("\n1. a video + audio file comes back as the NestedTensor pair, values untouched")
v, a = av(12)
p = write("pair.latent", {"video": v, "audio": a}, "h3_motion_context_av_v1")
latent, width, height, frames, report = run(p)
check("samples is a NestedTensor", isinstance(latent["samples"], NestedTensor), True)
ov, oa = latent["samples"].unbind()
check("video identical, no rescale", bool(torch.equal(ov, v)), True)
check("audio identical, no rescale", bool(torch.equal(oa, a)), True)
check("width / height in pixels", (width, height), (W * 16, H * 16))
check("frames", frames, latents_to_frames(12))
check("no mask invented", "noise_mask" in latent, False)
check("format tag reported", "h3_motion_context_av_v1" in report, True)

print("\n2. the extension does not matter, only the contents")
p = write("pair.safetensors", {"video": v, "audio": a})
check("loads as .safetensors", isinstance(run(p)[0]["samples"], NestedTensor), True)

print("\n3. a core latent_tensor file loads as a plain video latent, NOT rescaled")
p = write("core.latent", {"latent_tensor": v})          # no version marker on purpose
latent, width, height, frames, report = run(p)
check("plain tensor", isinstance(latent["samples"], NestedTensor), False)
check("values as stored (core would divide by 0.18215)",
      bool(torch.equal(latent["samples"], v)), True)
check("report says there is no audio", "audio   : none" in report, True)

print("\n4. half-precision files come back float32")
p = write("half.latent", {"video": v.half(), "audio": a.half()})
ov, oa = run(p)[0]["samples"].unbind()
check("dtypes", (ov.dtype, oa.dtype), (torch.float32, torch.float32))

print("\n5. saved masks are restored as a pair")
vm = torch.ones([1, 1, 12, H, W]); am = torch.zeros([1, 1, 2, a.shape[3]])
p = write("masked.latent", {"video": v, "audio": a,
                            "video_noise_mask": vm, "audio_noise_mask": am})
latent = run(p)[0]
check("noise_mask is a NestedTensor", isinstance(latent.get("noise_mask"), NestedTensor), True)

print("\n6. mismatched stream lengths load, with a warning in the report")
v2, a2 = av(12, audio_t=10)
p = write("short_audio.latent", {"video": v2, "audio": a2})
check("warned", "WARNING" in run(p)[4], True)

print("\n7. an off-grid length loads and reports frames=0")
v3, a3 = av(12)
p = write("offgrid.latent", {"video": v3[:, :, :9].contiguous(), "audio": a3})
latent, _w, _h, frames, report = run(p)
check("frames is 0", frames, 0)
check("says so", "OFF the 5j+2 grid" in report, True)

print("\n8. wrong files are refused by name")
def refused(tensors, needle):
    try:
        read_av_file(write("bad.latent", tensors))
    except ValueError as e:
        return needle in str(e)
    return False
check("another model's latent", refused({"latent_tensor": torch.zeros(1, 4, 8, 8)},
                                        "different model"), True)
check("no latent keys at all", refused({"weights": torch.zeros(2)}, "this file has: weights"), True)
check("bad audio shape", refused({"video": v, "audio": torch.zeros(1, 32, 100)},
                                 "audio tensor"), True)
check("batch mismatch", refused({"video": v, "audio": torch.zeros(2, 32, 2, 8)},
                                "batch"), True)

print("\n9. the file list is .latent and .safetensors only")
import folder_paths
real = folder_paths.get_input_directory
folder_paths.get_input_directory = lambda: TMP
open(os.path.join(TMP, "notes.txt"), "w").close()
names = nodes_latentio._latent_files()
folder_paths.get_input_directory = real
check("no stray files", all(n.endswith((".latent", ".safetensors")) for n in names), True)
check("found the test files", "pair.latent" in names and "pair.safetensors" in names, True)

print("\n10. save -> load round trip is exact, masks included")
from mmh3tools.nodes_latentio import MMH3SaveAVLatent, SAVE_FORMAT
from safetensors import safe_open
OUT = os.path.join(TMP, "out"); INP = os.path.join(TMP, "inp")
os.makedirs(OUT); os.makedirs(INP)
real_in, real_out = folder_paths.get_input_directory, folder_paths.get_output_directory
folder_paths.get_input_directory = lambda: INP
folder_paths.get_output_directory = lambda: OUT

v, a = av(12)
vm = torch.rand([1, 1, 12, H, W]); am = torch.rand([1, 1, 2, a.shape[3]])
src = {"samples": NestedTensor([v, a]), "noise_mask": NestedTensor([vm, am])}
res = MMH3SaveAVLatent.execute(src, "latents/MMH3", "output")
passthrough, path = res.result
check("latent passed through untouched", passthrough is src, True)
check("saved under output/latents", os.path.dirname(path), os.path.join(OUT, "latents"))
check("named with a counter", os.path.basename(path), "MMH3_00001_.latent")
check("ui entry points at it", res.ui["latents"][0],
      {"filename": "MMH3_00001_.latent", "subfolder": "latents", "type": "output"})
with safe_open(path, "pt") as f:
    check("format tag", (f.metadata() or {}).get("format"), SAVE_FORMAT)
back = run(path)[0]
bv, ba = back["samples"].unbind()
bvm, bam = back["noise_mask"].unbind()
check("video exact", bool(torch.equal(bv, v)), True)
check("audio exact", bool(torch.equal(ba, a)), True)
check("masks exact", bool(torch.equal(bvm, vm) and torch.equal(bam, am)), True)
check("no temp file left behind", os.listdir(os.path.dirname(path)), ["MMH3_00001_.latent"])

print("\n11. a second save does not overwrite the first")
_l, path2 = MMH3SaveAVLatent.execute(src, "latents/MMH3", "output").result
check("counter advanced", os.path.basename(path2), "MMH3_00002_.latent")

print("\n12. destination=input lands where the loader lists, subfolder and all")
_l, path3 = MMH3SaveAVLatent.execute({"samples": NestedTensor([v, a])},
                                     "latents/MMH3", "input").result
check("saved under input/latents", os.path.dirname(path3), os.path.join(INP, "latents"))
check("the loader lists it", nodes_latentio._latent_files(), ["latents/MMH3_00001_.latent"])

print("\n13. a plain mask on an AV latent, and a plain video latent, both survive")
pm = torch.rand([1, 1, 12, H, W])
_l, p4 = MMH3SaveAVLatent.execute({"samples": NestedTensor([v, a]), "noise_mask": pm},
                                  "plainmask", "output").result
back = run(p4)[0]
check("plain mask restored as a plain tensor",
      (not isinstance(back["noise_mask"], NestedTensor))
      and bool(torch.equal(back["noise_mask"], pm)), True)
_l, p5 = MMH3SaveAVLatent.execute({"samples": v}, "videoonly", "output").result
back = run(p5)[0]
check("video-only latent round-trips plain", bool(torch.equal(back["samples"], v)), True)

print("\n14. half precision / other devices are stored as float32; non-H3 is refused")
_l, p6 = MMH3SaveAVLatent.execute({"samples": NestedTensor([v.half(), a.half()])},
                                  "half", "output").result
check("float32 on disk", run(p6)[0]["samples"].unbind()[0].dtype, torch.float32)
for label, bad in (("an SD latent", torch.zeros(1, 4, 8, 8)),
                   ("a 16-channel video latent", torch.zeros(1, 16, 5, 8, 8))):
    try:
        MMH3SaveAVLatent.execute({"samples": bad}, "bad", "output")
        check("refuses " + label, False, True)
    except ValueError:
        check("refuses " + label, True, True)
check("a refused save leaves no file", [f for f in os.listdir(OUT) if f.startswith("bad")], [])

folder_paths.get_input_directory, folder_paths.get_output_directory = real_in, real_out

print("\n" + ("ALL PASS" if not fails else "FAILURES: %s" % fails))
sys.exit(1 if fails else 0)
