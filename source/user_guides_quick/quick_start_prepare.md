# Development Environment Preparation

(dev_env_prepare)=

This section describes the environment setup required before using the `Pulsar2` toolchain: what files are included in the release package, how to choose among the three installation methods, and step-by-step instructions for each method.

:::{hint}
This guide uses **Pulsar2 8.0** as an example. The steps are identical for other versions—simply replace `8.0` with your target version number.
:::

## System Requirements

| Item | Requirement | Notes |
| --- | --- | --- |
| Operating System | Linux x86_64 / Linux aarch64 | `wheel` and `package` methods support Linux only; `Docker` also works on macOS / Windows |
| Python | 3.12 | `axnn` wheels are built for `cp312` only (`>=3.12,<3.13`) |
| Docker | 20.10 or later | Required for the Docker method only |
| Disk Space | ≥ 10 GB (Docker); ≥ 5 GB (wheel) | Loaded Docker image is ~3.3 GB; wheel environment is ~2.4 GB |
| Memory | ≥ 8 GB | ≥ 32 GB recommended for LLM compilation |

## Obtain the Release Package

`Pulsar2` releases are published on the following platforms. Navigate to the desired version directory and download the files you need:

- [Hugging Face](https://huggingface.co/AXERA-TECH/Pulsar2)
- [ModelScope](https://modelscope.cn/models/AXERA-TECH/Pulsar2)

:::{note}
- Prefer the latest official release, such as `8.0`.
- Directories containing `temp` in their names are hotfix builds intended for verifying specific issues and are not recommended as production baselines.
:::

## Release Package Directory Tree

Taking `8.0` as an example, the release directory contains the following files (actual sizes may vary slightly):

```text
pulsar2_8.0/
├── README.md                                          # Release notes
├── ax_pulsar2_8.0.tar.gz                              # Full Docker image (3.85 GB)
├── ax_pulsar2_8.0_lite.tar.gz                         # Lite Docker image (1.11 GB)
├── ax_pulsar2_8.0_package.tar.gz                      # Full portable package (3.49 GB)
├── ax_pulsar2_8.0_lite_package.tar.gz                 # Lite portable package (0.83 GB)
├── ax_pulsar2_8.0_diff_pulsar2_8.0.tar.gz             # Incremental Docker image (for upgrades)
├── ax_pulsar2_8.0_lite_diff_pulsar2_8.0_lite.tar.gz   # Incremental lite Docker image
└── ax_pulsar2_8.0_doc.tar.gz                          # Offline documentation (75 MB)
```

Some releases (such as hotfix builds) also provide the following Python wheels for direct installation into a Python environment:

```text
├── axnn-8.0-cp312-cp312-linux_x86_64.whl              # x86_64 compiler toolchain wheel (28 MB)
├── axnn-8.0-cp312-cp312-linux_aarch64.whl             # aarch64 compiler toolchain wheel (24 MB)
├── torch_axera-0.1.0-cp312-cp312-linux_x86_64.whl    # PyTorch NPU backend (x86_64, 1.4 MB)
├── torch_axera-0.1.0-cp312-cp312-linux_aarch64.whl    # PyTorch NPU backend (aarch64, 1.4 MB)
├── sglang_axera-0.5.18-py3-none-any.whl               # SGLang AXERA adapter package (14 MB)
└── sgl_kernel_axera-0.1.0-py3-none-any.whl            # SGLang custom kernels (264 KB)
```

## File Descriptions

| File | Purpose | Usage |
| --- | --- | --- |
| `ax_pulsar2_8.0.tar.gz` | Full Docker image | `docker load -i`, see *Docker Image Installation* |
| `ax_pulsar2_8.0_lite.tar.gz` | Lite Docker image with smaller footprint | `docker load -i` |
| `ax_pulsar2_8.0_package.tar.gz` | Portable package with bundled Python 3.12 and all dependencies | Extract and run `./bin/pulsar2`, see *Portable Package Installation* |
| `ax_pulsar2_8.0_lite_package.tar.gz` | Lite portable package with smaller footprint | Same as above |
| `ax_pulsar2_8.0_diff_pulsar2_8.0.tar.gz` | Incremental Docker image update (requires existing `8.0` base image) | `docker load -i` without re-downloading the full image |
| `ax_pulsar2_8.0_doc.tar.gz` | Offline documentation | Extract and open `public/index.html` in a browser |
| `axnn-*-whl` | Compiler toolchain providing the `pulsar2` CLI, `axnn.dsl`, and PYRUN simulation | `pip install`, see *Python Wheel Installation* |
| `torch_axera-*-whl` | PyTorch NPU backend | Install as needed for LLM inference deployment |
| `sglang_axera-*-whl` / `sgl_kernel_axera-*-whl` | AXERA adaptation for the SGLang serving framework | Install as needed for LLM serving deployment |

Differences among the three distribution formats:

- **Docker image**: Ready out of the box with an isolated environment; ideal for quick verification and production compilation.
- **Python wheel**: Installs directly into conda / venv and allows `import axnn`; ideal for development, debugging, and writing AXDSL kernels.
- **Portable package**: Extract and run with no internet required for dependency installation; ideal for environments without Docker permissions or with restricted network access.

:::{hint}
To write custom NPU kernels with `AXDSL` and run PYRUN simulations, refer to the
[AXDSL Community Tutorial (in Chinese)](https://axdsl-community-tutorial.readthedocs.io/zh-cn/latest/).
:::

## Docker Image Installation

### Install Docker

For minimum requirements and OS-specific installation instructions, refer to:

- [Install Docker Desktop on macOS](https://docs.docker.com/desktop/setup/install/mac-install/)
- [Install Docker Engine on Linux](https://docs.docker.com/engine/install/)
- [Install Docker Desktop on Windows](https://docs.docker.com/desktop/setup/install/windows-install/)

After installation, verify the Docker version:

```shell
$ sudo docker -v
Docker version 20.10.7, build f0df350
```

### Load the Docker Image

```shell
$ sudo docker load -i ax_pulsar2_8.0.tar.gz
Loaded image: pulsar2:8.0
```

For the lite image, load `ax_pulsar2_8.0_lite.tar.gz`, whose image tag is `pulsar2:8.0-lite`.
If the `8.0` image is already loaded locally, you can upgrade by loading only the incremental diff package:

```shell
$ sudo docker load -i ax_pulsar2_8.0_diff_pulsar2_8.0.tar.gz
```

Confirm that the image has been loaded:

```shell
$ sudo docker image ls
REPOSITORY   TAG   IMAGE ID       CREATED         SIZE
pulsar2      8.0   xxxxxxxxxxxx   9 seconds ago   3.27GB
```

### Start the Container

```shell
$ sudo docker run -it --net host --rm -v $PWD:/data pulsar2:8.0
```

- `-v $PWD:/data`: Mounts the current directory as `/data` inside the container for models and datasets.
- `--net host`: Uses the host network directly.
- `--rm`: Automatically removes the container on exit to avoid leftovers.

The `pulsar2` runtime environment is pre-configured inside the container; no additional dependencies are needed.

### Verify Installation

```shell
root@xxx:/data# pulsar2 version
version: 8.0
commit: xxxxxxxx
```

## Python Wheel Installation

The wheel method installs the toolchain into an isolated Python environment, which is well suited for development, debugging, and integration. **Python 3.12** is required.

:::{hint}
`axnn` wheels are distributed per architecture (`x86_64` / `aarch64`). Install the wheel matching your machine using the commands below.
:::

### Create a Python Environment

Using conda:

```shell
$ conda create -y -n axnn python=3.12
$ conda activate axnn
```

Or using venv:

```shell
$ python3.12 -m venv ~/axnn-env
$ source ~/axnn-env/bin/activate
```

### Install `axnn`

```shell
$ cd /path/to/release
$ pip install --upgrade --upgrade-strategy eager \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    "./axnn-8.0-cp312-cp312-linux_x86_64.whl[cpu]"
```

:::{hint}
`[cpu]` installs the CPU build of `torch`. Internet access is required to download dependencies; if using an internal PyPI mirror, also configure `pip`'s `index-url`.
:::

### Verify Installation

```shell
$ pulsar2 version
version: 8.0
commit: xxxxxxxx

$ which pulsar2
/home/<user>/miniforge3/envs/axnn/bin/pulsar2
```

### Upgrade and Uninstall

```shell
$ pip install --upgrade "./axnn-<new_version>-...whl[cpu]"
$ pip uninstall axnn
```

## Portable Package Installation

`package` is a self-contained, installation-free runtime environment that works right after extraction—no Docker or pre-installed Python required. Supported on Linux `x86_64` and `aarch64`.

```shell
$ tar -zxvf ax_pulsar2_8.0_package.tar.gz
$ cd ax_pulsar2_8.0_package
$ ./bin/pulsar2 version
```

Directory structure:

```text
ax_pulsar2_8.0_package/
├── bin         # Executables; entry point is ./bin/pulsar2
├── install     # HASP license files
├── lib         # Runtime shared libraries; override path with PULSAR2_LIB_PATH
├── python3     # Bundled Python 3.12 runtime; override path with PULSAR2_PYTHON_PATH
├── pulsar2     # Core toolchain files
└── README.md
```

:::{hint}
Base dependencies in `lib` and `python3` rarely change across versions. You can place them in a shared directory and reuse them via `PULSAR2_LIB_PATH` and `PULSAR2_PYTHON_PATH`, replacing only the `pulsar2` directory when upgrading.
:::

## Installation Method Comparison

| Criterion | Docker Image | Python Wheel | Portable Package |
| --- | --- | --- | --- |
| Setup Difficulty | Low | Medium | Low |
| Privilege Required | `sudo` / `docker` group | Regular user | Regular user |
| Size | 3.85 GB (lite 1.11 GB) | ~2.4 GB (with deps) | 3.49 GB |
| Internet Required | No | Yes (for deps) | No |
| Debuggability | Moderate | High (`import axnn`) | Moderate |
| Best For | Quick verification, production builds | Development, debugging, AXDSL | No Docker access, air-gapped hosts |

## Data Preparation

(prepare_data)=

:::{hint}
The original models, datasets, images, and simulation tools required for subsequent **model compilation** and **simulation** are provided in `quick_start_example`: {download}`Click to download the example file <https://github.com/xiguadong/assets/releases/download/v0.1/quick_start_example.zip>`. Extract and copy them into your working directory (`/data` inside the container for Docker, or a local directory for wheel / package).
:::

```shell
root@xxx:~/data# ls
config  dataset  model  output  pulsar2-run-helper
```

- `model`: Original `ONNX` model `mobilenetv2-sim.onnx` (pre-optimized with `onnxslim`)
- `dataset`: Calibration dataset archive required for offline quantization (PTQ Calibration; supports `tar`, `tar.gz`, `gz`, etc.)
- `config`: Compilation configuration file `config.json`
- `output`: Output directory for build artifacts
- `pulsar2-run-helper`: Helper tool for running `axmodel` simulation on x86 hosts

Once data preparation is complete, the directory tree looks like:

```shell
root@xxx:/data# tree -L 2
.
├── config
│   ├── mobilenet_v2_build_config.json
│   └── yolov5s_config.json
├── dataset
│   ├── coco_4.tar
│   └── imagenet-32-images.tar
├── model
│   ├── mobilenetv2-sim.onnx
│   └── yolov5s.onnx
├── output
└── pulsar2-run-helper
    ├── cli_classification.py
    ├── cli_detection.py
    ├── models
    ├── pulsar2_run_helper
    ├── requirements.txt
    ├── setup.cfg
    ├── sim_images
    ├── sim_inputs
    └── sim_outputs
```

## Troubleshooting

| Symptom | Cause | Solution |
| --- | --- | --- |
| `docker: command not found` | Docker is not installed | Install Docker as described above |
| `permission denied ... docker.sock` | Current user is not in the `docker` group | Run with `sudo`, or add your user to the `docker` group and log in again |
| `Unsupported wheel on this platform` | Python version or architecture mismatch | Use Python 3.12 and pick the matching `linux_x86_64` or `linux_aarch64` wheel |
| `pulsar2: command not found` | Environment is not activated | Run `conda activate axnn`, or invoke `./bin/pulsar2` with its full path |
| `pip install` stalls when downloading `torch` | Slow default PyPI index | Keep `--extra-index-url` and configure a local/regional `pip` mirror |
| Large disk usage after loading image | Extracted image takes ~3.3 GB | Use the `lite` image, or upgrade using incremental diff packages |

After completing environment setup, continue with the Quick Start guide for your target chip platform, such as {doc}`Quick Start(AX650) <quick_start_ax650>`.
