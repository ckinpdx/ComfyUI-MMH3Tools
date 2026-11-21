"""Saving an H3 AV latent to disk and reading it back.

Core's `LoadLatent` reads exactly one tensor, `latent_tensor`, so it can hold a plain
latent of any shape but never an H3 AV pair: video `[B,24,T,h,w]` and audio
`[B,32,2,T40]` are two tensors of different rank and cannot share one key. Files that
carry the pair store them as `video` and `audio`, and core fails on those with a
KeyError.

MMH3SaveAVLatent writes the pair (and its noise mask) under those keys, tagged
`mmh3tools_av_v1`. MMH3LoadAVLatent reads both layouts. A `video` + `audio` file comes back as the NestedTensor pair
every H3 node expects; a core `latent_tensor` file comes back as the plain latent it
is. The tensors are returned AS STORED -- no rescale. Core's loader multiplies by
1/0.18215 when its version marker is absent, which is an SD1.5 convention and would
corrupt an H3 latent.
"""

import logging
import os

import torch

from comfy.nested_tensor import NestedTensor
from comfy_api.latest import io

from .common import (
    AUDIO_T_DIM,
    FPS,
    VAE_SPATIAL,
    VIDEO_T_DIM,
    frames_to_audio_t,
    latents_to_frames,
    on_grid,
)

EXTENSIONS = (".latent", ".safetensors")
SAVE_FORMAT = "mmh3tools_av_v1"
DESTINATIONS = ["output", "input"]
NONE_FOUND = "<no latent files in input/>"

VIDEO_CHANNELS = 24
AUDIO_CHANNELS = 32


def _latent_files():
    """`.latent` and `.safetensors` files in ComfyUI's input folder, subfolders included.

    Subfolders are walked because MMH3SaveAVLatent's default prefix is `latents/...`,
    and a file it saved into input/ has to be visible here without being moved.
    """
    try:
        import folder_paths
        root = folder_paths.get_input_directory()
        found = []
        for folder, _dirs, files in os.walk(root):
            for f in files:
                if f.lower().endswith(EXTENSIONS):
                    rel = os.path.relpath(os.path.join(folder, f), root)
                    found.append(rel.replace(os.sep, "/"))
        return sorted(found)
    except Exception:
        return []


def read_av_file(path):
    """Load a latent file. Returns (samples, noise_mask_or_None, format_tag, layout).

    layout is "av" for a video+audio pair, "video" for a video tensor alone.
    """
    from safetensors import safe_open

    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    tag = meta.get("format", "")
    name = os.path.basename(path)

    video = tensors.get("video")
    audio = tensors.get("audio")
    if video is None and "latent_tensor" in tensors:
        video = tensors["latent_tensor"]          # core SaveLatent layout
        tag = tag or "core latent_tensor"

    if video is None:
        raise ValueError(
            "%s holds no latent this node understands. It reads a `video` + `audio` "
            "pair or core's `latent_tensor`; this file has: %s"
            % (name, ", ".join(sorted(tensors)) or "nothing"))
    video = video.float()
    if video.ndim != 5 or video.shape[1] != VIDEO_CHANNELS:
        raise ValueError(
            "%s: the video tensor is %s and an H3 video latent is [B, %d, T, h, w]. "
            "This is a latent for a different model."
            % (name, list(video.shape), VIDEO_CHANNELS))

    plain_mask = tensors.get("noise_mask")
    if plain_mask is not None:
        plain_mask = plain_mask.float().contiguous()

    if audio is None:
        return video.contiguous(), plain_mask, tag, "video"

    audio = audio.float()
    if audio.ndim != 4 or audio.shape[1] != AUDIO_CHANNELS or audio.shape[2] != 2:
        raise ValueError(
            "%s: the audio tensor is %s and an H3 audio latent is [B, %d, 2, T]."
            % (name, list(audio.shape), AUDIO_CHANNELS))
    if audio.shape[0] != video.shape[0]:
        raise ValueError("%s: video batch is %d and audio batch is %d."
                         % (name, video.shape[0], audio.shape[0]))

    mask = plain_mask
    vm, am = tensors.get("video_noise_mask"), tensors.get("audio_noise_mask")
    if vm is not None and am is not None:
        mask = NestedTensor([vm.float().contiguous(), am.float().contiguous()])
    return NestedTensor([video.contiguous(), audio.contiguous()]), mask, tag, "av"


class MMH3LoadAVLatent(io.ComfyNode):
    """Load an H3 AV latent file from ComfyUI's input folder."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3LoadAVLatent",
            display_name="MiniMax H3 Load AV Latent",
            category="MMH3Tools/latent",
            description=(
                "Load an H3 AV latent from ComfyUI's `input/` folder. Core's Load "
                "Latent reads a single tensor and cannot hold the video + audio pair; "
                "this reads files that store them as `video` and `audio`, and returns "
                "the AV latent the H3 nodes expect. A core `.latent` holding an H3 "
                "video latent loads too, as a plain audio-less latent.\n\n"
                "The values are returned exactly as stored, with no rescale."
            ),
            inputs=[
                io.Combo.Input(
                    "latent", options=_latent_files() or [NONE_FOUND],
                    tooltip="`.latent` and `.safetensors` files in `input/`, subfolders "
                            "included. Press R to refresh after adding one."),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.Int.Output(display_name="frames"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def _path(cls, latent):
        import folder_paths
        return folder_paths.get_annotated_filepath(latent)

    @classmethod
    def validate_inputs(cls, latent):
        if not latent or latent == NONE_FOUND:
            return "No latent file chosen. Put one in ComfyUI's input folder and press R."
        import folder_paths
        if not folder_paths.exists_annotated_filepath(latent):
            return "Latent file not found in input/: %s" % latent
        return True

    @classmethod
    def fingerprint_inputs(cls, latent):
        # size + mtime, not a content hash: these files run to hundreds of MB
        try:
            st = os.stat(cls._path(latent))
            return "%s:%d:%d" % (latent, st.st_size, st.st_mtime_ns)
        except Exception:
            return latent

    @classmethod
    def execute(cls, latent) -> io.NodeOutput:
        samples, mask, tag, layout = read_av_file(cls._path(latent))
        out = {"samples": samples}
        if mask is not None:
            out["noise_mask"] = mask

        video = samples.unbind()[0] if layout == "av" else samples
        audio = samples.unbind()[1] if layout == "av" else None
        latent_t = int(video.shape[VIDEO_T_DIM])
        width = int(video.shape[4]) * VAE_SPATIAL
        height = int(video.shape[3]) * VAE_SPATIAL
        grid_ok = on_grid(latent_t)
        frames = latents_to_frames(latent_t) if grid_ok else 0

        lines = ["MMH3 Load AV Latent", "",
                 "  file    : %s" % latent,
                 "  format  : %s" % (tag or "(untagged)"),
                 "  video   : %s -> %d x %d px" % (list(video.shape), width, height)]
        if grid_ok:
            lines.append("  length  : %d latents = %d frames = %.2fs at %d fps"
                         % (latent_t, frames, frames / FPS, FPS))
        else:
            lines.append("  length  : %d latents, OFF the 5j+2 grid -- trim before "
                         "decoding; `frames` is 0" % latent_t)
        if audio is None:
            lines.append("  audio   : none -- this is a plain video latent, not an AV pair")
        else:
            audio_t = int(audio.shape[AUDIO_T_DIM])
            lines.append("  audio   : %s" % list(audio.shape))
            if grid_ok and audio_t != frames_to_audio_t(frames):
                note = ("audio is %d latents and %d frames of video wants %d -- the "
                        "two streams are different lengths"
                        % (audio_t, frames, frames_to_audio_t(frames)))
                lines.append("  WARNING : " + note)
                logging.warning("[MMH3LoadAVLatent] %s: %s", latent, note)
        lines.append("  mask    : %s" % ("restored" if mask is not None else "none"))

        logging.info("[MMH3LoadAVLatent] %s -> %dx%d, %d latents, %s",
                     latent, width, height, latent_t, layout)
        return io.NodeOutput(out, width, height, frames, "\n".join(lines))


def write_av_file(path, latent, metadata=None):
    """Write a latent dict to `path` in the layout read_av_file reads. Returns layout.

    Only `samples` and `noise_mask` are stored. Written to a temp name and renamed, so
    a loader never lists a half-written file.
    """
    from safetensors.torch import save_file

    def prep(t):
        return t.detach().to("cpu", torch.float32).contiguous()

    samples = latent["samples"]
    tensors = {}
    if isinstance(samples, NestedTensor):
        parts = samples.unbind()
        if len(parts) != 2:
            raise ValueError("expected 2 nested tensors (video, audio), got %d" % len(parts))
        tensors["video"], tensors["audio"] = prep(parts[0]), prep(parts[1])
        layout = "av"
    elif hasattr(samples, "ndim") and samples.ndim == 5:
        tensors["video"] = prep(samples)
        layout = "video"
    else:
        raise ValueError(
            "this is not an H3 latent: `samples` is %s, and an H3 latent is a video + "
            "audio pair or a plain 5D video tensor. Use core's Save Latent for other "
            "models." % (list(samples.shape) if hasattr(samples, "shape") else type(samples)))
    if tensors["video"].shape[1] != VIDEO_CHANNELS:
        raise ValueError("the video tensor is %s and an H3 video latent has %d channels."
                         % (list(tensors["video"].shape), VIDEO_CHANNELS))

    mask = latent.get("noise_mask")
    if isinstance(mask, NestedTensor):
        parts = mask.unbind()
        if len(parts) == 2:
            tensors["video_noise_mask"] = prep(parts[0])
            tensors["audio_noise_mask"] = prep(parts[1])
    elif mask is not None:
        tensors["noise_mask"] = prep(mask)

    meta = {"format": SAVE_FORMAT}
    meta.update({k: str(v) for k, v in (metadata or {}).items()})
    tmp = path + ".tmp"
    try:
        save_file(tensors, tmp, metadata=meta)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return layout


class MMH3SaveAVLatent(io.ComfyNode):
    """Save an H3 AV latent to disk, video and audio together."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3SaveAVLatent",
            display_name="MiniMax H3 Save AV Latent",
            category="MMH3Tools/latent",
            description=(
                "Save an H3 AV latent as a `.latent` file that MiniMax H3 Load AV "
                "Latent reads back. Core's Save Latent stores one tensor and cannot "
                "hold the video + audio pair. The noise mask is saved with it; nothing "
                "else in the latent is.\n\n"
                "Set `destination` to `input` to write straight into ComfyUI's input "
                "folder, where the loader looks, instead of moving the file by hand."
            ),
            inputs=[
                io.Latent.Input("latent", tooltip="H3 AV latent, or a plain H3 video "
                                                  "latent."),
                io.String.Input(
                    "filename_prefix", default="latents/MMH3",
                    tooltip="Path and name prefix inside the destination folder. A "
                            "counter is appended, so nothing is overwritten."),
                io.Combo.Input(
                    "destination", options=DESTINATIONS, default="output",
                    tooltip="`output` matches core's Save Latent. `input` saves where "
                            "MiniMax H3 Load AV Latent lists files; press R there "
                            "afterwards."),
                io.Boolean.Input(
                    "save_metadata", default=True, optional=True,
                    tooltip="Embed the workflow in the file, as core does. Ignored "
                            "when ComfyUI runs with --disable-metadata."),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.String.Output(display_name="path"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, latent, filename_prefix="latents/MMH3", destination="output",
                save_metadata=True) -> io.NodeOutput:
        import folder_paths
        from .nodes_save import collect_metadata

        root = (folder_paths.get_input_directory() if destination == "input"
                else folder_paths.get_output_directory())
        full_folder, fname, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, root)
        file = "%s_%05d_.latent" % (fname, counter)
        path = os.path.join(full_folder, file)

        tags = {}
        if save_metadata:
            hidden = getattr(cls, "hidden", None)
            tags = collect_metadata(getattr(hidden, "prompt", None),
                                    getattr(hidden, "extra_pnginfo", None))
        layout = write_av_file(path, latent, tags)

        logging.info("[MMH3SaveAVLatent] %s (%s, %.1f MB)", path, layout,
                     os.path.getsize(path) / 1048576.0)
        return io.NodeOutput(
            latent, path,
            ui={"latents": [{"filename": file, "subfolder": subfolder,
                             "type": destination}]})
