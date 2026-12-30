# Web Demo

A FastAPI Web Demo with three views: **Live** (microphone or file upload with streaming text), **Multilingual (14)** (bundled samples across all 14 supported languages), and **Batch** (1 to 8 audio clips in one request).

## Start

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model), then from the Demo root in the activated environment:

```bash
bash demo/run.sh \
  --model-file models/targets/pnpu/cohere-transcribe-2.0-nano-Q8_0.pnpu \
  --mmproj-file models/targets/pnpu/mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu \
  --port 8080
```

Options:

| Option | Default | Description |
| --- | --- | --- |
| `--model-file` | `PANDORA_MODEL_FILE` | Encrypted `.pnpu` decoder file (required) |
| `--mmproj-file` | `PANDORA_MMPROJ_FILE` | Encrypted `.pnpu` audio encoder file (required) |
| `--load-threads` | `3` | Parallel load threads for PNPU initialization (`1..8`) |
| `--no-async-init` | off | Disable parallel initialization |
| `--host` | `0.0.0.0` | Listen address |
| `--port` | `8080` | HTTP port |

Open `http://<device-ip>:8080/` in a browser.

## Stop

Press `Ctrl+C` in the terminal where the server is running.
