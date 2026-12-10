# Web Demo

A FastAPI Web Demo with three views: **Live** (microphone or file upload with streaming text and clickable word timestamps), **Multilingual (14)** (bundled samples across all 14 supported languages), and **Batch** (1 to 8 audio clips in one request).

## Start

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model), then from the Demo root in the activated environment:

```bash
bash demo/run.sh --port 8080
```

Options:

| Option | Default | Description |
| --- | --- | --- |
| `--host` | `0.0.0.0` | Listen address |
| `--port` | `8080` | HTTP port |
| `--model-dir` | `./models` (or `PANDORA_MODEL_DIR`) | Path to the downloaded model folder |

Open `http://<device-ip>:8080/` in a browser.

## Stop

Press `Ctrl+C` in the terminal where the server is running.
