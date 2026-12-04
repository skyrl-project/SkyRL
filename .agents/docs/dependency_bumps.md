# Dependency Bumps

What to check and which tests to run when bumping a pinned dependency.

## Every bump

- Regenerate `uv.lock` and check in its diff that only the packages you meant to change actually changed.
- If the dependency has patches under `skyrl/backends/skyrl_train/patches/<dep>/`, read that
  directory's README. A patch whose text match no longer finds its target can **silently stop applying**,
  so check each patch against the new source.
- Rebase onto `main` before you run GPU CI. A stale base causes failures unrelated to the bump.

## torch

Every CUDA extension wheel is built for one torch version, so these move together with torch in
`pyproject.toml`:
- the `torch` pins in the `fsdp` and `megatron` extras, the `override-dependencies` entry, and
  `torchvision` (each torchvision release supports one torch minor)
- `flash-attn` (the combined FA2+FA4 wheel) and its `flash-attn-4` companion, both from the same
  `NovaSky-AI/skyrl-wheels` release
- `mamba-ssm`, `causal-conv1d` and the three Transformer Engine packages from Astral's index. TE's three
  packages all come from Astral: its `transformer-engine-torch` pins Astral's TE core.
- `fast-hadamard-transform` and `flash-mla`, plus the `torch` pin in 
 `fast-hadamard-transform`'s build dependencies

The new TE-torch build means a torch bump needs the full Transformer Engine test matrix below,
including the B200 MXFP8 rows.

**The CUDA compile toolkit.** TileLang, flashinfer's JIT and torch's extension builder compile CUDA code
at run time with `nvcc`. SkyRL points all of them at one toolkit: on package import it sets `CUDA_HOME`
to the newest `/usr/local/cuda-<major>.<minor>` with the CUDA major of the runtime wheels
(`skyrl/backends/skyrl_train/patches/cuda/toolkit.py`). In the images that is the base image's
`/usr/local/cuda-13.0`, the toolkit GPU CI already compiles with. A torch bump to another CUDA major needs
a toolkit of that major in the images. On B200, CUDA 13.0's nvcc compiles megatron-core's TileLang
SparseMLA kernel into one that returns wrong values for some shapes (measured in #2840); CUDA 13.3's does
not, and the Megatron worker warns about that pairing. The images do not carry a 13.3 or newer toolkit yet.

Without a toolkit under `/usr/local`, TileLang falls back to the `nvidia-cuda-nvcc` wheel. torch pins the
CUDA runtime wheels through `cuda-toolkit` (13.0.3 for torch 2.14.0+cu130), but not the compiler wheels, so
`constraint-dependencies` in `pyproject.toml` holds `nvidia-cuda-nvcc`, `nvidia-cuda-crt` and `nvidia-nvvm`
at the same CUDA release. Move them to the versions the new `cuda-toolkit` release lists for its `nvcc`
extra (`https://pypi.org/pypi/cuda-toolkit/<version>/json`). With a different major.minor, every kernel
compiled with the wheels' nvcc fails with `CUDA compiler and CUDA toolkit headers are incompatible`. GPU CI
does not exercise the wheels' nvcc, because its images have a system toolkit. The CPU megatron job does, in
`tests/backends/skyrl_train/test_pip_cuda_toolkit.py`.

torch also pins an exact `nvidia-cudnn-cu13`. When the image puts an older cuDNN on `LD_LIBRARY_PATH`,
cuDNN's sublibraries resolve to it and the first cuDNN op fails with
`CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`. TEMPORARY until the images are rebuilt without the system
cuDNN (#2636): `skyrl/backends/skyrl_train/patches/cudnn/preload.py` loads them from the wheel, and
`tests/backends/skyrl_train/gpu/gpu_ci/megatron/test_megatron_vlm_init.py::test_vlm_sft_hf_parity`
(a `Conv3d` through cuDNN) exercises it.

## Megatron-related bumps

For megatron-core and megatron-bridge, follow `skyrl/backends/skyrl_train/patches/megatron/README.md`.

For megatron-core, megatron-bridge **and vLLM** bumps, run the GLM-5.3-Flash roundtrip rows vs vLLM and
compare them with the measured values in that README's
[Reference values](../../skyrl/backends/skyrl_train/patches/megatron/README.md#reference-values) table,
then add a column for the bump.

## Transformer Engine

TE sits under every Megatron kernel path, so run **all** Megatron GPU CI. Apply the PR labels
(see `ci.md`):

| Label | Suite |
|---|---|
| `run_megatron_gpu_ci` | `SkyRL-GPU-Megatron` (`megatron` marker) |
| `run_megatron_gpu_ci_models` | `Megatron-Model-GPU-CI` (`megatron_models` marker) |
| `run_h100_gpu_ci` | `H100-GPU-CI` (`h100` marker: FP8 blockwise rows, router replay, LoRA models, ...) |

CI has no Blackwell runners. Run the MXFP8 rows **manually on a B200** box:

```bash
RAY_ADDRESS=local uv run --isolated --extra dev --extra megatron \
  pytest -m b200 -k mxfp8 -v -s tests/backends/skyrl_train/gpu/gpu_ci/megatron/test_megatron_models.py \
  > /tmp/mxfp8.log 2>&1
```

Put the B200 results in the PR description.

Also check:
- The TE patches in `patches/te/` (see that directory's README), such as the FA2 `head_dim` gate.
- **The NVRTC runtime the TE JIT uses.** TE loads `/usr/local/cuda`'s NVRTC ahead of the pip one,
  and since 2.19 it compiles against the pip CUDA headers. On a box with a CUDA 12.x toolkit that mismatch
  fails MXFP8 RMSNorm with `NVRTC_ERROR_COMPILATION`. `patches/te/pin_nvrtc.py` pins `NVRTC_HOME` to the
  pip CUDA. Its tripwire test tells you when the patch can be deleted.
