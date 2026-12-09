# TensorFold Flash-Next engine for Spark AI Hub

TensorFold's Zig engine (`tensorfold-native`) for **Qwen3.8-Flash-Next** on the NVIDIA DGX Spark
(aarch64, GB10 sm_121), as a pre-built image for [Spark AI Hub](https://github.com/WaxacaBytes/spark-ai-hub).

It is the engine of [Mia's AI Lab's single-Spark recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold),
built exactly as their `scripts/prepare.sh` builds it, at their commit `4238157` (2026-11-30, patches 0001–0013,
NVIDIA FP4): NVIDIA's PyTorch 26.07 container, Zig 0.17.0, [TensorFold](https://github.com/ashhart/TensorFold)
[v1.2.7](https://github.com/ashhart/TensorFold/releases/tag/v1.2.7) (`93a2e93`) with Mia's patches and its kernels
embedded in the binary, libjpeg-turbo and libwebp's decoder for image input, PDFium from the pinned pypdfium2 wheel for
PDF input (`--vision-pdf`), `libtfvideo.so` over a static FFmpeg 9.0.2 for video input, and `libtfgrammar.so` from
TensorFold's v1.2.7 release (structured output, `tool_choice: "required"`). Mia's recipe compiles this on every machine
that runs it and publishes no image of it; this repo builds it once, in CI, so the Hub's recipes pull it.

`libtfvideo.so` sits in `/opt/tensorfold/libexec/tfvideo`, off the loader's path, as in Mia's image: a server takes
video parts only when that directory is on `LD_LIBRARY_PATH` (Mia's `VIDEO=1`) and it is started with
`--vision-video-tokens`.

| Tag | |
|---|---|
| `v1.2.7-93a2e93-2d53e041c157` | the tag Mia's `scripts/config.sh` computes for this build (TensorFold commit + hash of the patches, Dockerfile and pins) |
| `v1.2.7-93a2e93-8c6d4102b116` | the previous build (Mia `b956dba`: TensorFold v1.2.7, patches 0001–0005), kept for recipes pinned to it |
| `v1.1.4-eab8582-da5e32ac724a` | the previous build (Mia `fd3f43e`: TensorFold v1.1.4, patches 0001–0017), kept for recipes pinned to it |
| `zig-db28187-c0a2df4c680d` | the previous build (Mia `656879f`: TensorFold `zig-flashnext` db281878, patches 0001–0015), kept for recipes pinned to it |
| `latest` | the newest build from `main` |

**No weights in this image.** Each Hub recipe bakes its checkpoint in on top:

| Hub recipe | Checkpoint |
|---|---|
| `tensorfold-qwen38-flash-next-nvfp4` | [`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local), NVIDIA's quantization-aware-distilled FP4 (Mia's default) |
| `tensorfold-qwen38-flash-next-uncensored-keys-nvfp4` | the same, with drowzeys's Keys house-qsa abliteration overlay grafted in (Mia's `ABLIT=1`) |

Serve it the way Mia's `start.sh` does: `tensorfold-native serve <checkpoint dir> --name … --context 262144 --parallel 5
--kv-cache fp8 --vision --vision-pdf --vision-video-tokens 16384 …` with the `TF_FLASHNEXT_*` / `TENSORFOLD_*` settings from their `scripts/config.sh`.

## Licenses

TensorFold is Apache-2.0 (code written before 0.6.0 also keeps its MIT notice); Mia's patches and scripts are MIT.
Their LICENSE and NOTICE files are in the image at `/opt/tensorfold/share/doc/tensorfold/`. The base image is NVIDIA's
PyTorch container, under NVIDIA's container license.
