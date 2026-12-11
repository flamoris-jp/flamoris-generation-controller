# Initial LTX-Video I2V contract

Controller #37: declaration version 4, metadata schema 4,
`video.profile=ltx-video-v1`, existing schema-11 video recipes.
Initial source slice for one native silent I2V path using LTXVImgToVideo,
LTXVConditioning, CFGGuider, ManualSigmas, SamplerCustomAdvanced,
native VAEDecode and fixed MP4/H.264 output.

- One managed start image, batch size 1, 32-pixel dimensions, 64–1024 per
  side, maximum 832×832 pixels.
- 9–161 frames on the 8n+1 grid, 1–32 integer FPS driving conditioning and
  output together, maximum duration 10.1 seconds.
- 1–50 strictly decreasing decimal sigma steps from 1 to 0.
- Installed-node metadata and operator policy still apply. No implicit
  download, runtime activation or provider fallback.

Interfaces: ComfyUI revision c194dd00cd42aa18d9dbf27d977bf6b85d9ea565,
[LT nodes](https://github.com/Comfy-Org/ComfyUI/blob/c194dd00cd42aa18d9dbf27d977bf6b85d9ea565/comfy_extras/nodes_lt.py)
and [custom sampler nodes](https://github.com/Comfy-Org/ComfyUI/blob/c194dd00cd42aa18d9dbf27d977bf6b85d9ea565/comfy_extras/nodes_custom_sampler.py).
Synthetic semantic tests are not production API exports or live qualification.
Matching Studio projection, full registration/build/submit tests, reviewed
API export, model compatibility and actual clip acceptance remain necessary.
SeedVR2, RIFE and SeedVC are not part of this slice.
