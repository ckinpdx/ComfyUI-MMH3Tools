"""A filmstrip of the chunks finished so far, on the preview node's OWN widget.

A chunked render is the case where a progress bar tells you least: it says step
34 of 160 and nothing about whether chunk 2 is looking at the right footage, or
whether the piece has drifted off its own opening. The information exists -- each
chunk's latent is in hand the moment it is written back -- and it was thrown away.

Three ideas here come from other packs, reimplemented rather than copied:

  1. **The preview is a WRAPPER the sampler discovers, not sampler code**
     (hradec's ComfyUI-HR-Endless-Sampler, Apache-2.0). Wiring this node registers
     a callable on the model patcher; the sampler asks for it and gets None when
     nobody wired one, so the feature costs nothing when it is off.
  2. **Frame spans follow FRAME_PER_TOKEN** (same source). Latents do not cover
     equal spans -- the first of every 17-frame group covers ONE frame and the rest
     four -- so "every Nth latent" is not evenly spaced in time.
  3. **The image is addressed to THIS node, not the executing one** (KJNodes'
     ModelPreviewOverrideKJ). Core's `UNENCODED_PREVIEW_IMAGE` channel always lands
     on whichever node is running, so two live previews cannot coexist -- the second
     overwrites the first. Taking the node's own `unique_id` and sending a custom
     event to a DOM widget is what makes the picture, the audio and an attention map
     separable. It costs a small front-end; there is no core route to "put this
     image on that node".

The decode is this pack's own choice: `latent_rgb_factors` off `MiniMaxH3Video`, a
24x3 linear projection. No model file, no VAE, no download, one matmul. It is an
APPROXIMATION -- colour is indicative, fine detail is not there at all. It answers
"is this the right shot, in the right order, moving the right way", which is what
the numbers cannot answer.
"""

import io as pyio
import logging
import math
import queue
import threading
import wave

import torch

from comfy_api.latest import io

EVENT = "mmh3_live_preview"

# comfy.model_patcher wrapper slot, used as a registry keyed on the patcher.
#
# Core CALLS whatever sits in this slot -- WrapperExecutor.execute does
# `self.wrappers[self.idx](self, *args, **kwargs)` -- so the value cannot be a bare
# config dict. Registering one raised `'dict' object is not callable` from inside
# sampling, after the first chunk had already been queued. It is a pass-through
# callable that carries the config as an attribute instead.
PREVIEW_KEY = "mmh3_live_preview"

# The first latent of each group covers one frame, the rest cover four.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

FPS = 24                # H3's own frame rate; real-time playback means this
MAX_STRIP = 16          # past this the strip is unreadable at any sane width
TILE_MIN = 64
SHEET_MAX = 16000        # WebP's hard limit is 16383 per side

# node_id -> the tiles that node last accumulated, so MMH3 Get Timeline Frames can
# hand them back as a real IMAGE after the run. A live preview is transient by
# nature; the frames it drew are worth keeping.
_FRAMES = {}
_FRAMES_LOCK = threading.Lock()

# (node_id, kind) -> (bytes, mime) of what that node last drew, served over HTTP.
# kind is "image" (the sprite sheet) or "audio" (a WAV of the same timeline).
#
# The websocket event carries METADATA ONLY. Core's publish loop awaits every
# connected socket in turn, so a large frame on the socket -- an animated WebP is
# hundreds of KB, base64 makes it a third bigger again -- stalls progress events for
# every client until the slowest one has drained it. The browser fetches the bytes
# from `/mmh3/preview?node_id=` instead, latest-wins: reassigning an <img>'s src
# aborts the load in flight, so a slow tab falls behind by at most one frame and
# never queues. The `seq` in the event is the cache-buster.
_MEDIA = {}
_MEDIA_SEQ = 0
_MEDIA_LOCK = threading.Lock()
_ROUTE_REGISTERED = False


def _store_media(node_id, image, mime, audio=None):
    """Store the sprite and (optionally) its WAV under ONE seq, so the client never
    pairs a new picture with an old sound."""
    global _MEDIA_SEQ
    key = str(node_id)
    with _MEDIA_LOCK:
        _MEDIA_SEQ += 1
        _MEDIA[(key, "image")] = (image, mime)
        if audio is None:
            _MEDIA.pop((key, "audio"), None)
        else:
            _MEDIA[(key, "audio")] = (audio, "audio/wav")
        return _MEDIA_SEQ


def _register_media_route():
    """GET /mmh3/preview?node_id=<id>&kind=image|audio -> what `_send` last stored.

    Registered at import, which is when ComfyUI loads custom nodes -- before the
    aiohttp app is started, the only time a route can still be added. Guarded so
    the module imports cleanly with no server (tests, `python -c`).
    """
    global _ROUTE_REGISTERED
    if _ROUTE_REGISTERED:
        return
    try:
        from aiohttp import web
        from server import PromptServer
    except ImportError:
        return
    server = getattr(PromptServer, "instance", None)
    if server is None:
        return

    @server.routes.get("/mmh3/preview")
    async def _preview_media(request):
        node_id = request.rel_url.query.get("node_id", "")
        kind = request.rel_url.query.get("kind", "image")
        with _MEDIA_LOCK:
            entry = _MEDIA.get((node_id, kind))
        if entry is None:
            return web.Response(status=404, text="no preview %s stored for node %r"
                                % (kind, node_id))
        body, mime = entry
        return web.Response(body=body, content_type=mime,
                            headers={"Cache-Control": "no-store"})

    _ROUTE_REGISTERED = True


_register_media_route()

# The encode runs on its own thread, so the sampler never waits for Pillow.
#
# An animated WebP is ONE file, so every chunk re-encodes the whole timeline so
# far -- hundreds of ms at max_frames, on the thread that would otherwise be
# starting the next chunk. The queue holds ONE pending job and the newest replaces
# it: a preview one chunk behind is still a preview, a queue that grows delivers
# frames later and later and never catches up. Latest-wins on this end matches
# what the browser does on its end. One worker for the module, not one per
# session; sessions are short-lived.
_ENCODE_QUEUE = queue.Queue(maxsize=1)
_ENCODER = None
_ENCODER_LOCK = threading.Lock()


def _ensure_encoder():
    global _ENCODER
    with _ENCODER_LOCK:
        if _ENCODER is None or not _ENCODER.is_alive():
            _ENCODER = threading.Thread(target=_encode_loop, name="mmh3-preview-encode",
                                        daemon=True)
            _ENCODER.start()


def _encode_loop():
    while True:
        job = _ENCODE_QUEUE.get()
        try:
            _encode_and_send(job)
        except Exception as error:
            # The sampler cannot see this any more, so it must not be fatal here
            # either: log, drop the frame, keep serving.
            logging.warning("[MMH3LivePreview] frame dropped after an encode error: %s",
                            error)
        finally:
            _ENCODE_QUEUE.task_done()


def _submit(job):
    """Queue a job, evicting a stale pending one rather than waiting."""
    _ensure_encoder()
    while True:
        try:
            _ENCODE_QUEUE.put_nowait(job)
            return
        except queue.Full:
            try:
                _ENCODE_QUEUE.get_nowait()
                _ENCODE_QUEUE.task_done()
            except queue.Empty:
                pass


def _sprite(tiles):
    """[H,W,3] tiles -> one roughly square sheet, row-major, plus its grid.

    A sheet rather than an animated file because an animation cannot be seeked,
    paused or kept in step with a sound: the browser draws frame
    floor(t * fps / stride) from the sheet at whatever `t` the audio (or a timer)
    says, so picture and sound cannot drift apart. It also encodes faster.
    """
    count = len(tiles)
    th = max(int(t.shape[0]) for t in tiles)
    tw = max(int(t.shape[1]) for t in tiles)
    cols = max(1, min(count, int(round(math.sqrt(count * th / float(tw))))))
    rows = int(math.ceil(count / float(cols)))
    # WebP refuses anything past 16383 px on a side. A tall tile on a long
    # timeline gets there, so the tiles shrink to fit rather than the encode
    # failing -- the timeline is the point, the tile size is a preference.
    scale = min(1.0, SHEET_MAX / float(cols * tw), SHEET_MAX / float(rows * th))
    if scale < 1.0:
        import comfy.utils
        th, tw = max(8, int(th * scale)), max(8, int(tw * scale))
        tiles = [comfy.utils.common_upscale(
            t.permute(2, 0, 1).unsqueeze(0), tw, th, "bilinear", "disabled"
        ).squeeze(0).permute(1, 2, 0) for t in tiles]
    sheet = torch.zeros((rows * th, cols * tw, 3), dtype=torch.float32)
    for i, t in enumerate(tiles):
        y, x = (i // cols) * th, (i % cols) * tw
        sheet[y:y + int(t.shape[0]), x:x + int(t.shape[1])] = t
    return sheet, {"cols": cols, "rows": rows, "tw": tw, "th": th, "count": count}


def _wav_bytes(mono, sr):
    """1-D float waveform in -1..1 -> 16-bit mono WAV."""
    pcm = (mono.clamp(-1.0, 1.0) * 32767.0).to(torch.int16).numpy().tobytes()
    buf = pyio.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm)
    return buf.getvalue()


def _encode_and_send(job):
    """Worker side: frames (+ audio) -> bytes -> _MEDIA -> metadata event."""
    from PIL import Image

    if job["frames"]:
        tiles = job["frames"]
    else:
        # Nothing banked yet: the step-by-step still, when that is switched on.
        tiles = [_tile([job["live"]], job["height"])[0].permute(1, 2, 0)]
    sheet, grid = _sprite(tiles)
    image = Image.fromarray((sheet.numpy() * 255.0).astype("uint8"))
    buf = pyio.BytesIO()
    image.save(buf, format="WEBP", quality=job["quality"], method=0)
    audio = job["audio"]
    wav = None
    if job["frames"] and audio is not None and audio.numel() > 0:
        wav = _wav_bytes(audio, job["sr"])

    seq = _store_media(job["node_id"], buf.getvalue(), "image/webp", wav)
    n = len(job["frames"])
    job["server"].send_sync(EVENT, {
        "node_id": job["node_id"],
        "seq": seq,
        "mime": "image/webp",
        "w": image.width,
        "h": image.height,
        "sprite": grid,
        "fps": job["fps"],
        "stride": job["stride"],
        "audio": wav is not None,
        "sr": job["sr"],
        "chunks": len(job["labels"]),
        "total": job["chunk_count"],
        "frames": n,
        "seconds": round(n * job["stride"] / float(job["fps"]), 2),
        "labels": job["labels"],
        "live": job["live_label"],
    }, job["client_id"])


def _suppress_default_previews():
    """Silence core's own previewer for the duration of a sample; returns a restore.

    Without this the sampler node keeps drawing its own latent preview alongside
    this node's, which is the thing that made the two look like duplicates. Every
    CONCRETE subclass is patched, not just the base: VHS wraps LatentPreviewer and
    would otherwise carry on emitting.
    """
    import latent_preview
    saved = []
    stack = [latent_preview.LatentPreviewer]
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if "decode_latent_to_preview_image" in cls.__dict__:
            saved.append((cls, cls.__dict__["decode_latent_to_preview_image"]))
            cls.decode_latent_to_preview_image = lambda self, *a, **k: None

    def restore():
        for cls, method in saved:
            cls.decode_latent_to_preview_image = method
    return restore


class _PreviewRegistration:
    """The OUTER_SAMPLE wrapper: carries config, and hooks the per-step callback.

    A chunked render is watched STEP by step, not chunk by chunk -- finding out a
    chunk was wrong only once it is finished is finding out too late. Core hands
    this wrapper the sampler's `callback` as positional arg 5
    (`executor.execute(noise, latent_image, sampler, sigmas, denoise_mask, callback,
    disable_pbar, seed, latent_shapes=...)`), and the callback is
    `(step, x0, x, total_steps)` -- so x0, the denoised prediction, is reachable on
    every step. Wrapping it is the only change; the original is always called.
    """

    def __init__(self, config):
        self.config = dict(config)
        self.session = None

    def __call__(self, executor, *args, **kwargs):
        session = self.session
        if session is None or not session.enabled:
            return executor(*args, **kwargs)

        args = list(args)
        original = args[5] if len(args) > 5 else None

        def callback(step, x0, x, total_steps):
            try:
                session.step(step, total_steps, x0)
            except Exception as error:                   # never break a render
                session.enabled = False
                logging.warning("[MMH3LivePreview] disabled after an error: %s", error)
            if original is not None:
                return original(step, x0, x, total_steps)

        if len(args) > 5:
            args[5] = callback
        restore = None
        try:
            if session.suppress_default:
                restore = _suppress_default_previews()
        except Exception as error:
            logging.info("[MMH3LivePreview] could not suppress the default preview: %s",
                         error)
        try:
            return executor(*args, **kwargs)
        finally:
            if restore is not None:
                restore()


def _wrappers_slot():
    import comfy.patcher_extension
    return comfy.patcher_extension.WrappersMP.OUTER_SAMPLE


def frames_for_latent(index):
    """How many pixel frames the latent at `index` stands for."""
    return FRAME_PER_TOKEN[int(index) % len(FRAME_PER_TOKEN)]


def span_frames(start, stop):
    """Pixel frames covered by latents [start, stop), on the real grid.

    Not `(stop - start) * 4`. A window that begins on a group boundary carries a
    single-frame latent, so the flat multiplication overstates it by three frames
    per group -- which is exactly the arithmetic that puts a preview's timing out
    of step with the clip it is previewing.
    """
    return sum(frames_for_latent(i) for i in range(int(start), int(stop)))


def _to_rgb(latent):
    """[C,T,H,W] video latent -> [T,H,W,3] in 0..1, by the format's own factors."""
    import comfy.latent_formats
    fmt = comfy.latent_formats.MiniMaxH3Video
    factors = getattr(fmt, "latent_rgb_factors", None)
    if not factors:
        return None
    x = latent.detach().to(dtype=torch.float32, device="cpu")
    if x.ndim == 5:
        x = x[0]
    c = x.shape[0]
    w = torch.tensor(factors, dtype=torch.float32)          # [C, 3]
    if w.shape[0] != c:
        # A latent whose channel count does not match the format is not something
        # to guess at -- a wrong projection produces a confident, meaningless image.
        return None
    bias = getattr(fmt, "latent_rgb_factors_bias", None)
    rgb = torch.einsum("cthw,cr->thwr", x, w)
    if bias:
        rgb = rgb + torch.tensor(bias, dtype=torch.float32)
    return rgb.add_(1.0).mul_(0.5).clamp_(0.0, 1.0)


def _tile(rgb_frames, height):
    """Frames -> one row, each scaled to `height`, concatenated on width."""
    import comfy.utils
    out = []
    for f in rgb_frames:
        img = f.permute(2, 0, 1).unsqueeze(0)               # [1,3,H,W]
        h, w = img.shape[2], img.shape[3]
        tw = max(TILE_MIN, int(round(w * (height / float(h)))))
        out.append(comfy.utils.common_upscale(img, tw, height, "bilinear", "disabled"))
    return torch.cat(out, dim=3)


class PreviewSession:
    """Accumulates one frame per finished chunk and pushes the strip."""

    def __init__(self, config, chunk_count):
        self.height = int(config.get("height", 96))
        self.quality = int(config.get("quality", 80))
        self.node_id = config.get("node_id")
        self.vae = config.get("vae")
        # The audio stream of the same timeline, when an audio VAE is wired: one
        # mono float waveform at `sr`, kept in lock-step with `frames` -- its
        # length is always round(len(frames) * stride * sr / fps) samples.
        self.audio_vae = config.get("audio_vae")
        self.audio = None
        self.sr = None
        self.suppress_default = bool(config.get("suppress_default", True))
        self.enabled = self.node_id is not None
        self.chunk_count = int(chunk_count)
        self.tiles = []
        self.labels = []
        # the chunk being sampled RIGHT NOW, and its live frame
        self.current = None
        self.live = None
        self.live_label = ""
        self.live_steps = bool(config.get("live_steps", False))
        self.fps = int(config.get("fps", FPS))
        self.stride = max(1, int(config.get("stride", 3)))
        self.max_frames = max(24, int(config.get("max_frames", 480)))
        # A whole chunk decodes at RENDER resolution before it is scaled down,
        # so this is the memory guard: 47 latents of 1344x768 is ~1.9 GB in fp32.
        self.max_decode_latents = max(2, int(config.get("max_decode_latents", 22)))
        # the playable timeline: one entry per KEPT frame, in clip order
        self.frames = []
        # the clip frame the timeline has reached; a later chunk's frames before it
        # are its carry, already shown, and are not appended again
        self.shown_until = 0
        if self.node_id is not None:
            with _FRAMES_LOCK:
                _FRAMES.pop(str(self.node_id), None)

    def set_chunk(self, index, v0, v1):
        """Called before a chunk starts, so the live frame can name itself."""
        self.current = (int(index), int(v0), int(v1))

    def step(self, step, total_steps, x0):
        """Per SAMPLING STEP. x0 is the denoised prediction, which is the whole
        point: a chunk that has gone wrong is visible at step 2, not after it has
        been paid for in full."""
        # Once the timeline exists it owns the widget: re-sending from here would
        # re-encode the whole animation on every step, which is the expensive thing
        # this design exists to avoid.
        if not self.enabled or x0 is None or not self.live_steps or self.frames:
            return
        video = x0.unbind()[0] if getattr(x0, "is_nested", False) else x0
        rgb = self._render(video)
        if rgb is None:
            return
        self.live = rgb[rgb.shape[0] // 2]
        i, v0, v1 = self.current if self.current else (0, 0, 0)
        self.live_label = "chunk %d  step %d/%d" % (i, int(step) + 1, int(total_steps))
        self._send()

    def _chunk_frames(self, video_latent, first_frame=0):
        """The frames of a finished chunk the timeline does not have yet.

        Returns (frames, skip, end): the kept frames scaled to the tile height, the
        chunk-local index of the first one, and the clip frame the chunk reaches.
        `first_frame` is the clip frame the chunk starts on.

        THE WHOLE CHUNK, in slices. A prefix was decoded once, capped at
        `max_decode_latents`, and a chunk longer than the cap simply lost its tail:
        the timeline cut from the cap to the next chunk's start, a jump forward at
        every seam. A chunk no longer than the cap had the opposite fault -- its
        opening latents are the carry from the previous chunk, so those frames were
        appended a second time and the timeline jumped back. Both are placement
        errors, so frames are now placed by clip position: a frame the timeline has
        already reached (`self.shown_until`) is dropped, whichever chunk drew it.

        Slicing composes exactly ON THE GRID and only there. A slice of 5j+2 latents
        starting on a multiple of 5 is a valid clip -- that is what every window is
        -- and covers 17j+5 frames, so consecutive slices that share 2 latents share
        exactly 5 frames, which the later slice drops. Cutting anywhere else is what
        once made playback run at half speed: 7 latents decode to 22 frames and 2 to
        5, and the temporal grid does not add up off its own boundaries.

        `stride` is counted on CLIP frames, not chunk frames, so the kept frames stay
        evenly spaced across a seam.
        """
        import comfy.utils
        lat = video_latent if video_latent.ndim == 5 else video_latent.unsqueeze(0)
        usable = int(lat.shape[2])
        # down to the nearest 5j+2, the only lengths the decoder reads whole
        while usable > 2 and usable % 5 != 2:
            usable -= 1
        if usable < 2:
            return [], 0, first_frame
        cap = max(7, self.max_decode_latents)       # 7 = the shortest slice that advances
        while cap % 5 != 2:
            cap -= 1

        def scaled(frame):
            f = frame.permute(2, 0, 1).unsqueeze(0)
            h, w = int(f.shape[2]), int(f.shape[3])
            tw = max(TILE_MIN, int(round(w * (self.height / float(h)))))
            return comfy.utils.common_upscale(
                f, tw, self.height, "bilinear", "disabled").squeeze(0).permute(1, 2, 0)

        out, skip, start = [], None, 0
        while True:
            n = min(cap, usable - start)
            piece = self._render(lat[:, :, start:start + n])
            if piece is None:
                break
            if int(piece.shape[0]) != span_frames(0, n):
                # not a VAE decode (latent_rgb_factors gives one image per LATENT), so
                # there is no frame grid to place on: keep the old strided prefix
                if start == 0:
                    out = [scaled(piece[i]) for i in range(0, int(piece.shape[0]), self.stride)]
                    skip = 0
                del piece
                break
            base = span_frames(0, start)             # chunk-local frame of piece[0]
            for j in range(0 if start == 0 else 5, int(piece.shape[0])):
                clip_frame = first_frame + base + j
                if clip_frame < self.shown_until or clip_frame % self.stride:
                    continue
                if skip is None:
                    skip = base + j
                out.append(scaled(piece[j]))
            del piece
            if start + n >= usable:
                break
            start += n - 2
        return out, skip or 0, first_frame + span_frames(0, usable)

    def _audio_samples(self, frame_count):
        """The waveform length that `frame_count` KEPT frames stand for."""
        return int(round(frame_count * self.stride * float(self.sr) / float(self.fps)))

    def _chunk_audio(self, audio_latent, kept_frames, skip_frames=0):
        """The sound under `kept_frames` kept frames of a finished chunk, mono.

        Cut to the frames, not to the latent: the video path keeps every stride-th
        frame from `skip_frames` into the chunk -- the frames before that are
        already on the timeline -- and the last kept frame is held a whole stride.
        The audio covers exactly that span, so the two stay in step at every chunk
        boundary and under the max_frames cap. The decode is core's own
        `vae_decode_audio`, loudness normalisation included, so the preview sounds
        the way the render will.
        """
        import comfy_extras.nodes_audio as nodes_audio
        lat = audio_latent if audio_latent.ndim == 4 else audio_latent.unsqueeze(0)
        seconds = (skip_frames + kept_frames * self.stride) / float(self.fps)
        lps = getattr(self.audio_vae.first_stage_model, "latents_per_second", 40)
        n = min(int(lat.shape[-1]), int(math.ceil(seconds * lps)) + 1)
        if n < 1:
            return None
        out = nodes_audio.vae_decode_audio(self.audio_vae, {"samples": lat[..., :n]})
        self.sr = int(out["sample_rate"])
        mono = out["waveform"][0].detach().to(dtype=torch.float32, device="cpu").mean(dim=0)
        mono = mono[int(round(skip_frames * float(self.sr) / float(self.fps))):]
        want = self._audio_samples(kept_frames)
        if mono.shape[0] < want:
            mono = torch.cat([mono, torch.zeros(want - mono.shape[0])])
        return mono[:want]

    def _render(self, video):
        """A [T,H,W,3] preview of a video latent, by VAE if one is wired."""
        if self.vae is not None:
            try:
                lat = video if video.ndim == 5 else video.unsqueeze(0)
                out = self.vae.decode(lat)
                if out.ndim == 5:
                    out = out[0]
                return out.detach().to(dtype=torch.float32, device="cpu").clamp(0, 1)
            except Exception as error:
                # One failure is enough; falling back keeps the preview alive rather
                # than turning a diagnostic into a second thing to debug.
                logging.info("[MMH3LivePreview] VAE decode failed (%s); falling back "
                             "to latent_rgb_factors for the rest of the run", error)
                self.vae = None
        return _to_rgb(video)

    def chunk(self, index, video_latent, v0, v1, audio_latent=None):
        """A finished chunk becomes real frames (and sound) on the timeline. Never raises.

        The whole chunk is decoded, not one frame: the timeline is meant to be
        WATCHED at speed, and the point of a chunk finishing is seeing what it
        actually did. Decoding happens in grid-aligned slices so a long chunk never
        materialises at full resolution all at once -- each slice is scaled to the
        tile height and the full-size tensor is dropped immediately.
        """
        if not self.enabled:
            return
        try:
            was_vae = self.vae is not None
            # A chunk that starts off the 5-latent grid (overlap 0 puts every chunk
            # after the first there) has no exact clip position: decoded alone, its
            # first latent reads as a 1-frame token whatever it is in the clip. Such
            # chunks carry nothing either, so they are simply appended end to end.
            on_grid_start = int(v0) % 5 == 0
            frames, skip, end = self._chunk_frames(
                video_latent, span_frames(0, v0) if on_grid_start else self.shown_until)
            if was_vae and self.vae is not None:
                self.shown_until = max(self.shown_until, end)
                if not frames and self.frames:
                    return          # every frame of this chunk is already on the timeline
            if frames:
                if self.audio_vae is not None and audio_latent is not None:
                    try:
                        piece = self._chunk_audio(audio_latent, len(frames), skip)
                        if piece is not None:
                            self.audio = piece if self.audio is None \
                                else torch.cat([self.audio, piece])
                    except Exception as error:
                        # Same rule as the video VAE: one failure, then silent for
                        # the rest of the run rather than a second thing to debug.
                        logging.info("[MMH3LivePreview] audio decode failed (%s); "
                                     "preview continues without sound", error)
                        self.audio_vae = None
                        self.audio = None
                self.frames.extend(frames)
                if len(self.frames) > self.max_frames:
                    del self.frames[:len(self.frames) - self.max_frames]
                if self.audio is not None:
                    # keep the sound the same length as the frames it sits under
                    want = self._audio_samples(len(self.frames))
                    if self.audio.shape[0] > want:
                        self.audio = self.audio[-want:]
                self.labels.append("%d: %d-%d (%df)"
                                   % (index, v0, v1, span_frames(v0, v1)))
                self.live = None
                self.live_label = ""
                with _FRAMES_LOCK:
                    _FRAMES[str(self.node_id)] = list(self.frames)
                self._send()
                return
            rgb = self._render(video_latent)
            if rgb is None:
                self.enabled = False
                logging.info("[MMH3LivePreview] no usable latent_rgb_factors for this "
                             "latent; preview off for this run")
                return
            # The MIDDLE of the chunk, not its first frame: chunk i's opening
            # latents are the carry from chunk i-1, so a strip of first frames is
            # largely a strip of the previous chunk.
            mid = rgb.shape[0] // 2
            self.tiles.append(rgb[mid])
            self.live = None
            self.live_label = ""
            self.labels.append("%d: %d-%d (%df)"
                               % (index, v0, v1, span_frames(v0, v1)))
            if len(self.tiles) > MAX_STRIP:
                self.tiles = self.tiles[-MAX_STRIP:]
                self.labels = self.labels[-MAX_STRIP:]
            with _FRAMES_LOCK:
                _FRAMES[str(self.node_id)] = list(self.tiles)
            self._send()
        except Exception as error:                       # never break a render
            self.enabled = False
            logging.warning("[MMH3LivePreview] disabled after an error: %s", error)

    def _send(self):
        """Hand the current state to the encoder thread and return at once.

        Snapshot, not reference: `self.frames` and `self.labels` are mutated by
        the sampler thread after this returns. The tensors themselves are never
        written again once made, so sharing them is safe.
        """
        try:
            from server import PromptServer
        except ImportError:
            self.enabled = False
            return
        server = getattr(PromptServer, "instance", None)
        if server is None:
            self.enabled = False
            return
        if not self.frames and self.live is None:
            return
        _submit({
            "server": server,
            "client_id": server.client_id,
            "node_id": self.node_id,
            "frames": list(self.frames),
            "audio": self.audio,
            "sr": self.sr,
            "live": self.live,
            "live_label": self.live_label,
            "labels": list(self.labels),
            "chunk_count": self.chunk_count,
            "height": self.height,
            "quality": self.quality,
            "stride": self.stride,
            "fps": self.fps,
        })


def begin_preview(model_patcher, chunk_count):
    """A session if something wired MMH3 Timeline Preview, else None.

    None is the ordinary case and the sampler must stay identical under it -- the
    whole point of discovering the preview rather than owning it.
    """
    try:
        wrappers = model_patcher.get_wrappers(_wrappers_slot(), PREVIEW_KEY)
    except Exception:
        return None
    for entry in wrappers or ():
        if isinstance(entry, _PreviewRegistration):
            # The wrapper reads the session off the registration, because the
            # per-step callback lives in the wrapper while the chunk loop lives in
            # the sampler. One object, both ends.
            entry.session = PreviewSession(entry.config, chunk_count)
            return entry.session
    return None


class MMH3LivePreview(io.ComfyNode):
    """Show the chunks as they finish, on this node."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3LivePreview",
            # The id stays: saved graphs reference it. Only the label moves, because
            # since 0.95.0 this extends per CHUNK -- "live" is what `live_steps`
            # opts into, so naming the whole node for it had it backwards.
            display_name="MMH3 Timeline Preview",
            category="MMH3Tools/sampling",
            description=(
                "Push a filmstrip of the chunks finished so far while MMH3 Looping "
                "Sampler runs. Wire it between the model and whatever builds the "
                "guider; it passes the model through unchanged and only registers "
                "itself, so the sampler behaves identically when it is absent.\n\n"
                "The image appears on THIS node, not on the sampler. Core's preview "
                "channel always addresses the executing node, so two live previews "
                "would overwrite each other; addressing this node's own id keeps them "
                "separable.\n\n"
                "One tile per finished chunk, taken from the MIDDLE of the chunk -- a "
                "chunk's opening latents are the carry from the one before it, so a "
                "strip of first frames would mostly show the previous chunk.\n\n"
                "The decode is `latent_rgb_factors`, a 24x3 projection of the latent. "
                "No model file, no VAE, one matmul -- and an APPROXIMATION: colour is "
                "indicative, fine detail is absent. It answers whether the shots are "
                "the right ones in the right order, which is what a step counter "
                "cannot.\n\n"
                "Wire `audio_vae` (the full H3 audio VAE) and the timeline plays "
                "WITH its sound, in step; the player then has play/pause, scrub and "
                "mute. Without it the picture plays on a timer.\n\n"
                "Any error switches the preview off for the run rather than "
                "interrupting it. Use MMH3 Get Timeline Frames to keep what it drew."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Int.Input(
                    "tile_height", default=96, min=32, max=512, step=8,
                    tooltip="Height of each tile in pixels; width follows the aspect. "
                            "The strip holds the last 16 chunks, so a tall tile on a "
                            "long render makes a very wide image."),
                io.Int.Input(
                    "jpeg_quality", default=80, min=30, max=100, step=1, optional=True,
                    tooltip="Quality of the preview transport only. Nothing here "
                            "reaches the render."),
                io.Int.Input(
                    "fps", default=24, min=1, max=60, step=1, optional=True,
                    tooltip="Playback rate of the timeline. H3 renders at 24, so 24 "
                            "plays it back at REAL TIME -- which is the only setting "
                            "that tells you anything about pacing."),
                io.Int.Input(
                    "frame_stride", default=3, min=1, max=17, step=1, optional=True,
                    tooltip="Keep every Nth decoded frame. 1 is every frame and the "
                            "most faithful; 3 is a third of the frames held three "
                            "times as long, which still plays at real time and costs "
                            "a third of the encode. Fidelity dial, not a speed dial."),
                io.Int.Input(
                    "max_frames", default=480, min=24, max=4000, step=24, optional=True,
                    tooltip="Cap on the timeline. Past it the oldest frames drop, so a "
                            "long render keeps a moving window rather than an "
                            "animation that grows without limit."),
                io.Boolean.Input(
                    "live_steps", default=False, optional=True,
                    tooltip="Also push a still of the chunk being sampled, every step. "
                            "Off by default: it replaces the playing timeline with a "
                            "frozen frame until the next chunk lands."),
                io.Boolean.Input(
                    "suppress_sampler_preview", default=True, optional=True,
                    tooltip="Silence ComfyUI's own latent preview on the sampler node "
                            "while this runs, so the two do not draw the same thing "
                            "twice. Restored when the sample ends."),
                io.Vae.Input(
                    "vae", optional=True,
                    tooltip="Optional true-colour decode. Wire a stock VAE Loader "
                            "at a TINY H3 decoder -- `taeh3.safetensors` in "
                            "`models/vae` -- and NOT the full VAE: this runs on "
                            "every sampling step.\n\n"
                            "Unwired, the preview uses `latent_rgb_factors`, a 24x3 "
                            "projection that costs a matmul and is approximate. A "
                            "decode that fails once falls back to that for the rest of "
                            "the run rather than failing the render."),
                io.Vae.Input(
                    "audio_vae", optional=True,
                    tooltip="Optional: decode each finished chunk's audio too, so the "
                            "timeline plays with its sound. Wire a stock VAE Loader at "
                            "the H3 audio VAE (`minimax_h3_audio_vae_fp32.safetensors`); "
                            "there is no tiny variant and none is needed -- an audio "
                            "chunk decodes in milliseconds. Sent as mono 16-bit WAV at "
                            "the VAE's rate. A decode that fails once leaves the preview "
                            "silent for the rest of the run rather than failing it."),
            ],
            outputs=[io.Model.Output(display_name="model")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, tile_height=96, jpeg_quality=80, fps=24, frame_stride=3,
                max_frames=480, live_steps=False, suppress_sampler_preview=True,
                vae=None, audio_vae=None) -> io.NodeOutput:
        import comfy.latent_formats
        if not getattr(comfy.latent_formats.MiniMaxH3Video, "latent_rgb_factors", None):
            raise ValueError(
                "MMH3LivePreview: this ComfyUI's MiniMaxH3Video latent format has no "
                "`latent_rgb_factors`, so there is nothing to project the latent "
                "through. Update ComfyUI, or remove this node.")
        node_id = cls.hidden.unique_id
        patched = model.clone()
        patched.add_wrapper_with_key(
            _wrappers_slot(), PREVIEW_KEY,
            _PreviewRegistration({
                "height": int(tile_height),
                "quality": int(jpeg_quality),
                "fps": int(fps),
                "stride": int(frame_stride),
                "max_frames": int(max_frames),
                "live_steps": bool(live_steps),
                "suppress_default": bool(suppress_sampler_preview),
                "vae": vae,
                "audio_vae": audio_vae,
                "node_id": None if node_id is None else str(node_id)}))
        logging.info("[MMH3LivePreview] registered on node %s; tile height %d",
                     node_id, int(tile_height))
        return io.NodeOutput(patched)


class MMH3GetPreviewFrames(io.ComfyNode):
    """Keep what the live preview drew."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3GetPreviewFrames",
            display_name="MMH3 Get Timeline Frames",
            category="MMH3Tools/sampling",
            description=(
                "The frames MMH3 Timeline Preview accumulated on its last run, as a real "
                "IMAGE batch -- one frame per chunk, in order. The live strip is "
                "transient; this is how it survives the run.\n\n"
                "Takes the preview's MODEL output so it runs after sampling rather "
                "than beside it. The model is passed straight through and is not "
                "read.\n\n"
                "Tiles are the same `latent_rgb_factors` approximation the preview "
                "shows, at their native latent resolution -- 1/16 of the render per "
                "side. Not a substitute for decoding."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="The MMH3 Timeline Preview node's model output. Only used to "
                            "order this node after the sampler."),
            ],
            outputs=[
                io.Image.Output(display_name="frames"),
                io.Int.Output(display_name="count"),
            ],
        )

    @classmethod
    def execute(cls, model) -> io.NodeOutput:
        with _FRAMES_LOCK:
            # A single preview node is the ordinary case; with several, the most
            # recently written wins rather than guessing which one was meant.
            tiles = []
            for key in reversed(list(_FRAMES)):
                if _FRAMES[key]:
                    tiles = list(_FRAMES[key])
                    break
        if not tiles:
            raise ValueError(
                "MMH3GetPreviewFrames: nothing recorded. MMH3 Timeline Preview has not "
                "run in this process, or the run it made was cached and never "
                "sampled.")
        h = max(int(t.shape[0]) for t in tiles)
        w = max(int(t.shape[1]) for t in tiles)
        import comfy.utils
        out = []
        for t in tiles:
            img = t.permute(2, 0, 1).unsqueeze(0)
            if img.shape[2] != h or img.shape[3] != w:
                img = comfy.utils.common_upscale(img, w, h, "bilinear", "disabled")
            out.append(img.squeeze(0).permute(1, 2, 0))
        return io.NodeOutput(torch.stack(out, dim=0), len(out))
