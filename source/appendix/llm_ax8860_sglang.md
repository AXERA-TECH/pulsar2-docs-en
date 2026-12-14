# LLM Deployment (AX8860, SGLang)

`AX8860` deploys large language models with `SGLang-axera`. Prebuilt NPU kernels and inference adapters are provided officially, so models can run as soon as the environment and weights are ready.

## Prerequisites

- An `AX8860P` development board flashed with Debian rootfs (Debian 13 includes `/usr/bin/python3.13`, which can be used directly as the runtime environment)
- Prebuilt NPU kernels required by SGLang
- **AXCL driver / runtime ≥ 0.7.0** (starting from `pyaxcl 0.7.0`, runtime version checks are enforced: if `libaxcl_rt.so` on the board is `0.6.0`, loading fails with `Incompatible AXCL 0.6.0; required >=0.7.0`)
- Corresponding `aarch64` wheels from the Pulsar2 9.0 release (listed below)

## Release Packages to Prepare

| File | Purpose |
| --- | --- |
| `sglang_axera-0.5.18-py3-none-any.whl` | AXERA adaptation for SGLang |
| `sgl_kernel_axera-0.1.0-py3-none-any.whl` | Custom SGLang kernels |
| `ax_kernels-0.1.0-py3-none-any.whl` | Runtime dependency of `sgl_kernel_axera` (pure Python) |
| `axnn-9.0-cp313-cp313-linux_aarch64.whl` | Compiler toolchain (on-board aarch64, Python 3.13) |
| `torch_axera-0.1.0-cp313-cp313-linux_aarch64.whl` | PyTorch NPU backend |
| `pyaxcl-0.7.0-py3-none-any.whl` | AXCL Python bindings |

When the board has internet access, `pip install sglang_axera` automatically resolves all Python dependencies from PyPI (including `triton`, `apache_tvm_ffi`, `llguidance`, `transformers`, etc.), so you do not need to install them manually one by one. For `torch`, make sure to install the `+cpu` build separately as shown below (the default PyPI build pulls in CUDA dependencies).

:::{note}
Use `linux_aarch64` wheels on the board; do not use `x86_64` wheels.
:::

## Install AXCL and `pyaxcl`

:::{note}
Installation steps for the core AXCL driver/runtime are pending; skip if your Debian rootfs already includes it.
:::

Install `pyaxcl` alongside the other native extensions:

```shell
pip install --no-deps pyaxcl-0.7.0-py3-none-any.whl
```

## On-Board Environment Setup

### Create a Python 3.13 venv

Starting from Pulsar2 9.0, the software stack requires Python ≥ 3.13 (the wheel specifies `Requires-Python: >=3.13,<3.14`). Debian 13 rootfs ships with Python 3.13, so you can create a venv directly without conda:

```shell
/usr/bin/python3.13 -m venv $HOME/sglang-env313
source $HOME/sglang-env313/bin/activate
```

:::{hint}
If the rootfs partition is low on space (verify with `df -h $HOME`), place the venv on a larger partition such as `/data`.
:::

### Install the Software Stack

```shell
# 1) CPU build of torch (note the +cpu suffix and --index-url; see note above)
pip install torch==2.13.0+cpu torchvision==0.28.0+cpu torchaudio==2.11.0+cpu \
  --index-url https://download.pytorch.org/whl/cpu

# 2) sglang_axera (automatically resolves triton / apache_tvm_ffi / llguidance / transformers, etc.)
pip install sglang_axera-0.5.18-py3-none-any.whl

# 3) Native extensions + kernels + AXCL bindings
pip install --no-deps \
  axnn-9.0-cp313-cp313-linux_aarch64.whl \
  torch_axera-0.1.0-cp313-cp313-linux_aarch64.whl \
  sgl_kernel_axera-0.1.0-py3-none-any.whl \
  ax_kernels-0.1.0-py3-none-any.whl \
  pyaxcl-0.7.0-py3-none-any.whl
```

Run a quick import smoke test after installation:

```shell
LD_LIBRARY_PATH=/usr/local/axhelix/lib python -c \
  "import torch, axnn, torch_axera, sgl_kernel_axera, triton, tvm_ffi; import axnn.dsl as ax; ax.init(chip_num=1); print('smoke OK')"
```

:::{note}
- Step 3 uses `--no-deps` so `pip` does not re-resolve dependencies and overwrite the pinned `torch` / `transformers` versions installed earlier.
- `torch_axera` is a CPython extension (`_C.cpython-313-aarch64-linux-gnu.so`), so changing the Python minor version requires rebuilding its wheel. The `.so` libraries in `axnn` are loaded via `ctypes` and have no CPython ABI binding.
:::

### Offline Deployment Environment

When the board cannot access PyPI, use the official offline environment bundle instead (a dual-architecture bundle supporting fully offline installation on both `x86_64` and `aarch64`).

**1. Download the bundle on an internet-connected host** ([HF repo `AXERA-TECH/Pulsar2`, revision `9.0`](https://huggingface.co/AXERA-TECH/Pulsar2/tree/9.0)):

```shell
python3 -m pip install -U huggingface_hub
hf download AXERA-TECH/Pulsar2 --revision 9.0 \
  --include "axera-axnn-env*.tar.gz" --local-dir .
```

**2. Transfer it to the board** (the archive is large, so multi-stream `scp` is faster; always verify the file size with `stat` afterwards, as interrupted transfers may silently truncate):

```shell
scp axera-axnn-env-*.tar.gz root@<board-ip>:/data/
```

**3. Extract and install on the board**:

```shell
cd /data
tar xzf axera-axnn-env-*.tar.gz
cd axera-axnn-env
sh install.sh                 # Installs into the extracted directory by default
# Or specify a custom target directory: DATA=/opt/axera-env sh install.sh
```

`install.sh` selects the architecture automatically via `uname -m`: on an `aarch64` board, it uses the bundled standalone CPython, `uv`, and offline wheelhouse to install all dependencies (including `triton`, `apache_tvm_ffi`, `llguidance`, etc.) without querying online indices; on an `x86_64` host, the same archive sets up the compiler-side environment. The installation provides:

| Item | Description |
| --- | --- |
| `sglang-env/` | Ready-to-use Python environment (bundled standalone CPython, independent of system `python3.13`) |
| `start.sh` | One-command launcher (`smoke` / `server` / `chat` / `stop`) |
| `scripts/` | Per-model launch scripts and examples |
| `sglang/cache/` | BRUN kernel cache directory (compiled on first run and reused for identical configurations) |

:::{note}
- The environment bundle contains only the runtime environment and **no model weights**; copy weights separately as described in the next section.
- This is an equivalent alternative to the "create venv + online install" path above—do not mix the two.
:::

## Copy Model to the Board

:::{note}
Official adapted model collection: <https://huggingface.co/collections/AXERA-TECH/ax8860-sglang> (continuously being expanded).
:::

### Qwen3-0.6B-FP4

Start with a small NVFP4 model to verify the environment. The Hugging Face repository is [`NVFP4/Qwen3-0.6B-FP4`](https://huggingface.co/NVFP4/Qwen3-0.6B-FP4) (~550 MB total).

Download on the board or an internet-connected host:

```shell
python3 -m pip install -U huggingface_hub
hf download NVFP4/Qwen3-0.6B-FP4 \
  --local-dir ./Qwen3-0.6B-FP4
```

If downloaded on a host machine, copy it to the board:

```shell
ssh root@<board-ip> 'mkdir -p /home/axera/sglang-axera/models'
rsync -avP ./Qwen3-0.6B-FP4/ \
  root@<board-ip>:/home/axera/sglang-axera/models/Qwen3-0.6B-FP4/
```

## Start the Server

:::{note}
Replace `/home/axera/sglang-axera/models/Qwen3-0.6B-FP4` in the example below with the actual model path on your board.
:::

```shell
RUN_MODE=BRUN \
SGLANG_PLATFORM=axera \
SGLANG_AXERA_INFERENCE_MODE=dynamic \
SGLANG_AXERA_KERNEL_CORE_NUM=4 \
python -m sglang.launch_server \
    --model-path /home/axera/sglang-axera/models/Qwen3-0.6B-FP4 \
    --device axera \
    --attention-backend axera \
    --kv-cache-dtype bfloat16 \
    --context-length 2044 \
    --max-total-tokens 4096 \
    --max-running-requests 1 \
    --chunked-prefill-size 256 \
    --page-size 256 \
    --host 127.0.0.1 \
    --port 30001 \
    --sampling-defaults openai \
    --disable-radix-cache \
    --disable-cuda-graph \
    --watchdog-timeout 7200
```

Key environment variables:

| Variable | Description |
| --- | --- |
| `RUN_MODE=BRUN` | On-board execution mode |
| `SGLANG_PLATFORM=axera` | Selects the AXERA platform |
| `SGLANG_AXERA_INFERENCE_MODE=dynamic` | Dynamic inference mode |
| `SGLANG_AXERA_KERNEL_CORE_NUM=4` | Uses 4 NPU cores |

Once the server is up, query it via the OpenAI-compatible API:

```shell
curl http://127.0.0.1:30001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-0.6B-FP4","messages":[{"role":"user","content":"Hello"}]}'
```

:::{hint}
Set the `model` field to the model directory name (the last path component of `--model-path`), such as `Qwen3-0.6B-FP4` in the example above.
:::

:::{note}
- Configure swap **only when the board runs out of memory** while loading/running a model:

  ```shell
  fallocate -l 16G /data/swapfile
  chmod 600 /data/swapfile
  mkswap /data/swapfile
  swapon /data/swapfile
  # Enable automatically at boot
  echo "/data/swapfile none swap sw 0 0" >> /etc/fstab
  free -m   # The Swap row should show ~16383
  ```

  Replace `/data/swapfile` with an available disk path on your board.
:::

## Benchmark Evaluation

After starting the server, open another terminal and run:

```shell
python3 -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 --port 30001 \
  --num-prompts 5 \
  --model /home/axera/sglang-axera/models/Qwen3-0.6B-FP4 \
  --dataset-name random --random-range-ratio 1 \
  --random-input-len 128 --random-output-len 128 \
  --max-concurrency 1
```

The parameters above are suitable for a smoke benchmark on `Qwen3-0.6B-FP4`; adjust input and output lengths for longer-context or sustained-throughput evaluation.

Key metrics to examine:

| Metric | Description |
| --- | --- |
| `Mean TTFT` | Time to first token, reflecting prefill performance |
| `Mean TPOT` / `Mean ITL` | Time per output token / inter-token latency, reflecting decode performance |
| `Output token throughput` | Output token throughput (tokens/s) |
| `Request throughput` | Completed requests per second |

## Comparison with llama.cpp

| Aspect | SGLang-axera | llama.cpp-axera |
| --- | --- | --- |
| Positioning | Serving-oriented, OpenAI-compatible API | Lightweight standalone, offline execution |
| Typical Use Cases | Multi-user serving, service integration | Single-board evaluation, edge devices |

## Troubleshooting

<!-- TODO -->

- **Device initialization or NPU invocation fails**: Verify that the AXCL runtime library is registered (`ldconfig -p | grep axcl_rt`) and that `slave_daemon` is running (`ps aux | grep '[s]lave_daemon'`).
- **`torch_axera._C` reports `undefined symbol: axclrtPeekAtLastError`**: The on-board AXCL runtime does not match the `torch_axera` wheel or the firmware is outdated; upgrade to the matching AXCL release.
- **`RuntimeError: Incompatible AXCL 0.6.0; required >=0.7.0`**: Enforced by `pyaxcl 0.7.0`. The Pulsar2 9.0 stack requires on-board AXCL driver/firmware ≥ 0.7.0.
- **`ModuleNotFoundError: No module named 'triton'` / `'tvm_ffi'`**: `triton` and `apache_tvm_ffi` are installed automatically with `sglang_axera`. This error usually occurs if Step 2 was run with `--no-deps` or dependency resolution was interrupted; re-install via `pip install triton==3.7.0 apache_tvm_ffi==0.1.15.post0`.
- **`ModuleNotFoundError: No module named 'sgl_kernel'`**: Check whether `SGLANG_USE_CPU_ENGINE` is still set to `1` in your environment.
- **`import torch` reports `libcublasLt.so not found`**: The default PyPI `torch` package (with CUDA dependencies) was installed. Reinstall the `+cpu` build from `download.pytorch.org/whl/cpu`.
- **`BRUN cache miss, compiling model`**: Triggered on the first run or whenever input shape, context length, or page size changes. Wait for compilation to complete; subsequent runs with the same configuration will reuse the cache.
