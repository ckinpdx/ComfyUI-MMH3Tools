"""Telling the model its frames are closer together, or further apart, than they are.

H3 places every row on a time axis: a video latent sits FRAME_RESCALE per pixel
frame after the one before it (1-4-4-4-4 frames a latent), an audio latent 1.0
after the one before it. Those positions are all the model knows about how much
time passes between two latents.

This scales that axis about the start of the clip. The latents, the frame count
and the decode are untouched: only the positions handed to RoPE change. The idea
is from Alex240z's H3 Re-Time, which sets one frame per latent and trains a LoRA
to read it; here the spacing is a free number, to see how far the base model bends.

Keyframe rows are anchored on the same timeline, so guide pictures move with the
video and guide audio with the audio. Reference rows sit before the clip and stay.
"""

import copy

import comfy.patcher_extension
from comfy.ldm.minimax.model import PackedLayout
from comfy_api.latest import io

WRAPPER_KEY = "mmh3_time_spacing"
PATCH = 2            # the DiT's spatial patch, in latents
SPACED = {"video": 0, "cond": 0, "audio": 1, "cond_audio": 1}


def spaced_layout(layout, video_spacing, audio_spacing):
    """A copy of `layout` with the clip's time axis scaled about its first frame."""
    va = next(a for a, _b, kind in layout.segments if kind == "video")
    pos = layout.position_ids.clone()
    origin = pos[va, 0].item()
    for a, b, kind in layout.segments:
        if kind in SPACED:
            spacing = (video_spacing, audio_spacing)[SPACED[kind]]
            pos[a:b, 0] = origin + (pos[a:b, 0] - origin) * spacing
    out = copy.copy(layout)
    out.position_ids = pos
    return out


class TimeSpacing:
    def __init__(self, video_spacing, audio_spacing):
        self.video_spacing = video_spacing
        self.audio_spacing = audio_spacing

    def __call__(self, executor, x, timestep, context, transformer_options={},
                 minimax_payload=None, **kwargs):
        payload = dict(minimax_payload or {})
        latent_t, lat_h, lat_w = x[0].shape[2:]
        # the signature core checks, after its pad to the 2x2 patch
        signature = (context.shape[1], latent_t, lat_h + lat_h % PATCH,
                     lat_w + lat_w % PATCH, x[1].shape[-1])
        layout = payload.get("layout")
        # the prebuilt layout is shared by every step of the run, so it is copied, never scaled in place
        if layout is None or layout.signature != signature:
            layout = PackedLayout(*signature, keyframes=payload.get("keyframes"),
                                  refs=payload.get("refs"))
        payload["layout"] = spaced_layout(layout, self.video_spacing, self.audio_spacing)
        return executor(x, timestep, context, transformer_options,
                        minimax_payload=payload, **kwargs)


class MMH3TimeSpacing(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3TimeSpacing",
            display_name="MiniMax H3 Time Spacing",
            category="MMH3Tools/model",
            description=(
                "Experimental. Scales the time positions the model is given, so it is "
                "told its latents are closer together or further apart than they are. "
                "The latents and the frame count do not change. Untested on the base "
                "model: it was trained on one spacing only, so expect it to break "
                "somewhere away from 1.0.\n\n"
                "With Spatial Tiles, wire this after it."
            ),
            inputs=[
                io.Model.Input("model", tooltip="H3 video model."),
                io.Float.Input("video_spacing", default=1.0, min=0.05, max=8.0, step=0.05,
                               tooltip="Scale on the time between video latents, and on "
                                       "where guide pictures sit. Below 1 says less time "
                                       "passes between latents, above 1 says more. 0.25 "
                                       "is Re-Time's one frame a latent. 1.0 is off."),
                io.Float.Input("audio_spacing", default=1.0, min=0.05, max=8.0, step=0.05,
                               tooltip="The same for the audio latents and guide audio. "
                                       "Set it equal to video_spacing to keep sound and "
                                       "picture on one clock; leave it at 1.0 to move "
                                       "the picture against the sound."),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, video_spacing, audio_spacing) -> io.NodeOutput:
        if video_spacing == 1.0 and audio_spacing == 1.0:
            return io.NodeOutput(model)
        m = model.clone()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                               WRAPPER_KEY, TimeSpacing(video_spacing, audio_spacing))
        return io.NodeOutput(m)
