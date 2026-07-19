# Model Decisions and Guardrails

## First geometry-detail experiment: original TRELLIS

Original TRELLIS exposes `TrellisTextTo3DPipeline.run_variant(mesh, prompt)`, which
directly matches the first mesh-plus-text de-risking experiment. Its implementation
normalizes and voxelizes the supplied mesh at 64 cubed, so it is a constraint, not a
guarantee of fine shape preservation. We will benchmark it rather than encode an
unsupported claim into the public API. [Upstream variant implementation](https://github.com/microsoft/TRELLIS/blob/main/trellis/pipelines/trellis_text_to_3d.py#L178-L266)

TRELLIS publishes a Linux/NVIDIA-oriented setup and a 16 GB NVIDIA GPU minimum; the 3090
meets that baseline but must still be measured with the chosen checkpoint/output settings.
[Upstream installation](https://github.com/microsoft/TRELLIS#installation)

### Local baseline status

The original-TRELLIS worker is now verified through the local API on the RTX 3090. A
normalized cube plus a fixed sci-fi-crate prompt produced a valid textured GLB within the
unit-box envelope, then released the GPU on worker exit. Its measured device-level peak
was 16.47 GB even though PyTorch reported 10.53 GB; custom CUDA extensions account for
the difference. The provider therefore has an 18 GB admission requirement plus a 1.5 GB
global reserve. Full pins and the benchmark record are in
[VERIFIED_LOCAL_DEPLOYMENT.md](VERIFIED_LOCAL_DEPLOYMENT.md).

This validates transport, resource lifecycle, and output safety—not visual adherence for
Cube-Bauhaus geometry. Ramps, thin beams, slopes, and openings remain the next benchmark
gate.

## TRELLIS.2 is a different provider type

TRELLIS.2 documents image-to-3D as its primary pipeline and separately supports PBR
texture generation for a supplied 3D shape/image pair. It is useful later as an
`image_to_asset` or `texture_mesh` provider, but not as a drop-in `mesh_glb + prompt`
detail provider. [TRELLIS.2 usage](https://github.com/microsoft/TRELLIS.2#usage)

Its published minimum is 24 GB VRAM, exactly the local 3090 capacity. It must use a
staged/low-VRAM profile and should be an experiment, not a concurrently loaded companion
to another 3D model.

## Hunyuan3D licensing: local use is permitted, EU fleet use is not

The published Hunyuan3D 2/2.1 licenses do not apply in the European Union, United
Kingdom, or South Korea. [Hunyuan3D 2.1 license](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE)

Correction 2026-07-18: an earlier revision of this document claimed this workspace is in
the EU. That was inferred from the OS language settings, which is not evidence of
location. The operator has confirmed that this machine and all local resources are
physically in the United States, so local Hunyuan3D use is license-eligible. The
"LA-local-only" deployment scope in the ComfyUI worker/gateway configs is the correct
operator assertion. The exclusion still applies to the planned German remote GPU fleet:
never deploy Hunyuan3D there.

## Quantization and training

Quantization is a provider-specific profile (`fp16`, `int8`, `4-bit`) validated against a
particular checkpoint and custom operators. It is never a generic core toggle.

Training is separate: register an output checkpoint only with dataset version, base model,
configuration, precision, evaluation, and hash. A later proprietary or hackathon model
is another provider manifest and worker; it cannot replace local preprocessing,
validation, proxy-mesh, cache, or placement components.
