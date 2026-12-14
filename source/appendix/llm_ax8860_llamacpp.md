# LLM Deployment (AX8860, llama.cpp)

`AX8860` runs large language models on its 4-core NPU using `llama.cpp` + `ggml-axera`. Prebuilt NPU kernels and on-board binaries are provided officially, so models run out of the box once downloaded.

- Model: `Qwen3.8-27B` (GGUF MXFP4 quantized)
- Capabilities: Supports both text and image inputs
- Server decoding: Uses the model's built-in MTP head for speculative decoding (3 draft tokens per round)
- Performance: Continuously being optimized

This guide uses `Qwen3.8-27B-AX8860-llama.cpp` as an example. You can download the model from either platform:

- [Hugging Face](https://huggingface.co/AXERA-TECH/Qwen3.8-27B-AX8860-llama.cpp)
- [ModelScope](https://modelscope.cn/models/AXERA-TECH/Qwen3.8-27B-AX8860-llama.cpp)

## Requirements

- Platform: `AX8860`
- SDK: V0.5.0 or later (check with `cat /proc/ax_proc/version`)

## Model Files

| File | Description |
| --- | --- |
| `qwen3.8-27b-mxfp4.gguf` | Model weights (GGUF MXFP4, ~14.8 GB, md5 `32f5a603d4f75edb16ccf7ff3a35bdd6`) |
| `mmproj-qwen3.8-27b-bf16.gguf` | Vision encoder weights (BF16, ~931 MB, md5 `d2b989d06a0eb9109bab182ec2ff03f2`) |
| `bin/` | On-board llama.cpp binaries (statically linked; depends only on system `/opt/lib` and libc) |
| `kernels/` | NPU kernels: prefill, decode, verify (4-row speculative verification), ViT, output head, MTP heads (3), draft vocab head, and `manifest.json` |
| `run.sh` | Launch script |

:::{note}
The kernels contain no weights. Weights are converted from GGUF onto the NPU during loading; only a single copy is kept in NPU memory and shared between prefill and decode.
:::

## Running

Text completion:

```shell
./run.sh "The capital of France is" 64
```

Image description:

```shell
./run.sh -i bus.jpg "Describe this image." 256
```

CLI multi-turn chat:

```shell
./run.sh -c
```

Start the OpenAI-compatible server:

```shell
./run.sh -s 8080
```

```shell
curl http://<board>:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

When invoking the binaries directly, configure the following:

- `LD_LIBRARY_PATH=/opt/lib`
- `GGML_AXERA_KERNEL_DIR=<repo>/kernels`
- `-ngl 99`
- Maximum context `-c` is `16384`; the server requires `-np 1`
- Enable MTP speculative decoding on the server with `--spec-type draft-mtp --spec-draft-n-max 3` (omitting these flags uses standard decoding; text completion and CLI chat do not use MTP by default)
- Set `GGML_AXERA_PROF=1` to print per-stage timing on exit

## Performance Reference

Test environment: AX8860, SDK V0.5.1, 4 NPU cores.

| Metric | Result |
| --- | --- |
| 4k prompt (3,908 tokens) prefill | 3.18 s (1,231 tokens/s) |
| Decode (MTP speculative decoding, server) | 24 tokens/s |
| Decode (standard, 4k context) | 73 ms/token (13.5 tokens/s) |
| Image encoding (3,072 patches = 768 image tokens) | 0.28 s |

These figures reflect the current release and continue to improve.

## Verification Results

- `"The capital of France is"` → `"Paris. …"`
- Accurate image descriptions (vehicles, text, people)
- Chinese PPL: 10.85 (internal test set, `-c 512`)
- Speculative decoding output matches standard greedy decoding (every draft token is verified by the target model)
- Minor differences may occasionally occur across repeated runs with identical input (due to non-deterministic NPU accumulation order) without affecting output quality

## Known Limitations

- Exclusively occupies all 4 NPU cores at runtime; cannot run concurrently with other NPU workloads
- Single-sequence only; the server must be started with `-np 1`
- Maximum context length is `16384`

## Comparison with SGLang-axera

| Aspect | SGLang-axera | llama.cpp-axera |
| --- | --- | --- |
| Positioning | Serving-oriented, OpenAI-compatible API | Lightweight standalone, offline execution |
| Typical Use Cases | Multi-user serving, service integration | Single-board evaluation, edge devices |

## Related Links

- llama.cpp source: [ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp) (`axera-dev` @ `8407994`)
- NPU kernel source: [ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels) (`main` @ `d6e5301`)
