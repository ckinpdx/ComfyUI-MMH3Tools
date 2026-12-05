# `mmh3tools.live` — streaming a talking head chunk by chunk

`mmh3tools/live.py` is a Python API, not a node. It exists for real-time use: a caller
receives audio as it is spoken (a TTS stream, say) and must hand back video for each
piece before the next one is due. A graph cannot do that — it renders a whole clip — so
this module packages what the Looping Sampler does **per chunk** into an object that keeps
its state between calls.

It runs inside an initialised ComfyUI: in the server, or with ComfyUI used as a library
(the [Portravix](https://github.com/ckinpdx/portravix) avatar's face worker does the latter). It does no process setup of its own,
and the pack does not import it, so it changes nothing for the nodes.

## Use

```python
from mmh3tools.live import LiveConfig, LiveH3, build_conditioning, load_model, load_vae

cfg = LiveConfig(size=512, window_frames=56, steps=2, seed=1234)
model = load_model("fasth3_omniref_qad_nvfp4_comfy.safetensors")      # + sigma shift 12/3, kitchen attention
# or a regular base with a few-step LoRA and its own schedule:
#   cfg = LiveConfig(size=512, window_frames=56, seed=1234, sigmas=(0.99377, 0.86534, 0.0))
#   model = load_model("minimax_h3_ref2va_pruned_nvfp4.safetensors",
#                      lora="minimax_pi_h3_2step_fl2va_pruned_rank_64_fp16.safetensors")
vae = load_vae("minimax_h3_video_vae_int8_convrot.safetensors")
audio_vae = load_vae("minimax_h3_audio_vae_fp32.safetensors")
cond, template = build_conditioning(clip, vae, audio_vae, image, prompt, cfg)   # once; torch.save it
live = LiveH3(model, vae, audio_vae, cond, template, cfg)

live.render(silence)                       # first window: warm-up, colour anchor, first carry
frames, timing = live.render(audio)        # audio: live.samples_per_chunk float32 mono at cfg.audio_rate
```

- `image` is `[1, H, W, 3]` float in 0..1 (what LoadImage gives). It is resized with
  `ref_image_size="match"`.
- `prompt` is one H3 prompt in the usual structured format. It should describe someone
  talking to the camera, without the words: the words come from the audio, and changing
  the prompt per chunk would mean re-running the text encoder.
- `clip` is H3's text encoder (`CLIPLoader`, type `minimax`). It is the largest model
  involved and is evicted after the encode, so build the conditioning once and cache it.
- `render()` returns `(frames, timing)`: uint8 RGB `[frames_per_chunk, size, size, 3]` and
  `audio_s` / `sample_s` / `decode_s` / `total_s` / `drift_sd` (how far the carry had drifted
  from the colour anchor before correction, in anchor standard deviations).
- `carry_frames` (0.110.1): after a render with a carry, that window's own decode of its 5
  carried frames, uint8 `[5, size, size, 3]`, which `render()` leaves out of its output
  (`None` after the first window). They are the window's redraw of the previous window's
  last 5 frames, so a caller that holds those 5 frames back can cross-fade them into
  `carry_frames` and show the result in their place. That softens the seam at the cost of 5
  frames of delay. Portravix does this: the jump at each seam fell from 1.51x to 1.28x the
  ordinary frame-to-frame change (pi-H3 1.5, 512x512, one 21 s test, 2026-12-05).

### A different prompt per window (0.108.0)

`render(audio, cond=...)` uses `cond` for that window only; without it, the session's. The
use it was made for: a **listening** prompt while nobody speaks. A talking prompt over a
silent soundtrack tells the model she is speaking while the audio says she is not, and
the idle face mouths and pulls odd expressions. `build_conditionings()` encodes several
prompts for the same face in one text-encoder pass:

```python
(talk, idle), template = build_conditionings(clip, vae, audio_vae, image, [talk_prompt, idle_prompt], cfg)
live = LiveH3(model, vae, audio_vae, talk, template, cfg)
frames, _ = live.render(audio, cond=idle if not np.abs(audio).any() else None)
```

The carry runs across a switch as across any window, so motion stays continuous; the
expression changes over the window. Prompts must not contain `|` (the multi-prompt
separator) and must not be empty.

## What one window is

| | 39-frame window | 56-frame window |
|---|---|---|
| video latents | 12 | 17 |
| carried (latents / frames) | 2 / 5 | 2 / 5 |
| new frames returned | 34 (1.417 s) | 51 (2.125 s) |
| audio in per chunk at 48 kHz | 68,000 samples | 102,000 samples |
| audio latents in the window | 65 | 93 |

Per `render()`:

1. The new audio joins a history of `audio_context_s` (1 s) plus one window. The history is
   encoded with the audio VAE (core resamples to 32 kHz) and the window's latents are cut
   from the end, so the encoder always has left context. They are **pinned** (mask 0): the
   face follows the speech.
2. The window's video latent is zero except for the carry, the previous window's last 2
   latents (one 1-frame token, one 4-frame token), masked at `1 - carry_strength`.
3. Sampling runs through the Looping Sampler's own helpers (`_chunk_guider`,
   `_chunk_noise` with seed + window index, `_run_sampling`), cfg 1.
4. The last 2 latents become the next carry, colour-matched in latent space to the first
   window (`first_chunk_latent`, see `color_carry.py`) when `color_match` is on.
5. The whole window is decoded and the 5 carried frames dropped (the first window, which
   carried nothing, returns its last `frames_per_chunk` frames).

## The recipe and why

`carry_strength` 0.6 + `color_match` came out of 20 s chain tests (2026-10-23, FastH3 Omni
NVFP4, 512x512, one face reference): at 1.0 the carry passes each chunk's error on intact
and a static shot cooks (saturation and warmth climb, the face drifts); the colour match
alone holds colour but not identity or detail; 0.6 alone holds the face but still cooks;
both together held all three for 20 s, and the latent match costs nothing measurable. See
[`looping-sampler.md`](looping-sampler.md), §10 Observed.

## Attention biases (untested live)

`LiveConfig` takes `carry_bias` and `reference_bias`, both 0 (off) by
default. Either one set runs the model through **MiniMax H3 Carry Attention** when the
session is created, in all blocks: `reference_bias` above 0 makes every window read the
face reference more, and `carry_bias` below 0 makes a window read its 2 carried latents less. See
[`phrase-attention.md`](phrase-attention.md#carry-attention).

On a 173 s graph render, `carry_bias` -1 with `reference_bias` 2 held a static talking
head with no visible bake or drift. That was 12 steps on another checkpoint with a
12-latent carry at full strength. None of these has been run live: whether a 2-step
model responds the same way, and what the bias costs per forward, are both unmeasured.
The speed table below is without them.

## Speed (RTX 5090, 512x512, 2 steps, euler/simple)

| window | per chunk | of which | vs real time |
|---|---|---|---|
| 39 frames | ~1.36 s | 2 forwards ~0.35 s each, decode ~0.41 s, audio ~0.10 s | 0.96x |
| 56 frames | ~1.70 s | 2 forwards ~0.43 s each, decode ~0.62 s, audio ~0.10 s | 0.80x |

Measured inside a worker process with dynamic VRAM on (the legacy patcher overflowed the
32 GB card), the Comfy compiler off (it gained nothing: the forwards are compute-bound),
and `gc.freeze()` after warm-up (a full garbage collection of ComfyUI's object graph cost
0.24 s every few chunks without it). Resolution barely matters below 512 and costs from
544 up (2 steps, 39 frames: 0.73 s sampling at 512, 0.89 at 576, 1.11 at 640, 1.36 at
704); decode is ~0.55 s per window up to 640 and jumps between 640 and 672.

## Limits

- Batch 1, square output, one reference image.
- The carry is the smallest the grid allows (5 frames); the window length is the only
  latency/headroom trade: a 56-frame window has more headroom, a 39-frame one starts
  speech sooner.
- A faint colour step can show at window seams (the carry is corrected, the frames before
  it were not).
- Not reproducible bit for bit across processes.
