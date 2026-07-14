# OCR Eval

首个模型为 `allenai/olmOCR-2-7B-1025-FP8`。项目会逐页处理 PDF，并生成 OCR 文本、JSONL 页面日志、硬件报告和汇总文件。

项目支持 Linux/CUDA 和 macOS/MPS。RHEL 8.10 建议使用 Python 3.11+ 和 uv；RHEL 8 默认 Python 版本通常过旧，不要直接使用系统 Python。

## 本地预检与 mock 测试

安装依赖：

```bash
uv sync --extra test
```

```bash
uv run python -m ocr_eval \
  --runtime mock \
  --input /path/to/document.pdf \
  --output results/mock
```

本机直接加载模型前会进行硬件门禁。当前 M2 Pro/16 GB 环境默认不会加载该 8B 视觉语言模型；确认要实验性尝试时才使用 `--force-local`。

## NVIDIA Docker 推理服务

在 Linux + NVIDIA Container Toolkit 主机上：

```bash
docker compose build
docker compose up -d
uv run python -m ocr_eval \
  --runtime server \
  --model allenai/olmOCR-2-7B-1025-FP8 \
  --base-url http://localhost:8000 \
  --input /path/to/document.pdf \
  --output results/olmocr-2-7B-1025-FP8
```

首次运行会下载模型到 `weights/huggingface/`，请预留足够磁盘空间和 GPU 显存。真实模型结果目录默认被 `.gitignore` 忽略。

评估结果默认包含：

```text
results/<run>/
├── manifest.json
├── hardware.json
├── pages.jsonl
├── page-001.md
└── summary.md
```

## RHEL 8.10 服务器本地模型

服务器上已下载完整模型时，可以直接用本地目录运行。先确认目录至少包含 `config.json`、`*.safetensors` 和 tokenizer 配置：

```bash
find /data/models/olmOCR-2-7B-1025-FP8 -maxdepth 1 -type f \
  | grep -E 'config.json|safetensors|tokenizer|processor'
```

安装 uv 并创建 Python 3.11 环境：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.11
uv sync
```

在 NVIDIA GPU 服务器上直接运行：

```bash
CUDA_VISIBLE_DEVICES=7 \
HF_HUB_OFFLINE=1 \
PYTORCH_ENABLE_MPS_FALLBACK=0 \
uv run python -m ocr_eval \
  --runtime local \
  --model /data/models/olmOCR-2-7B-1025-FP8 \
  --input /path/to/document.pdf \
  --output results/olmocr-rhel8
```

服务器没有 NVIDIA GPU 时，`--runtime local` 仍可执行硬件预检，但不建议加载该 8B 模型。优先使用下面的 CUDA 容器路径。

使用本地模型目录启动容器服务：

```bash
MODEL_DIR=/data/models \
MODEL_PATH=/models/olmOCR-2-7B-1025-FP8 \
GPU_ID=7 \
docker compose up --build -d
```

其中 `7` 表示物理编号为 7 的 GPU，也就是第 8 张卡。进程内部通常会将它显示为 `cuda:0`，这是 `CUDA_VISIBLE_DEVICES` 的正常重编号行为。

然后在服务器或同网络客户端调用：

```bash
uv run python -m ocr_eval \
  --runtime server \
  --model allenai/olmOCR-2-7B-1025-FP8 \
  --base-url http://127.0.0.1:8000 \
  --input /path/to/document.pdf \
  --output results/olmocr-rhel8-server
```
