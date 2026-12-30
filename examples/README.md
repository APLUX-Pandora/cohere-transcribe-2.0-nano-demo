# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/transcribe_file.py](python/transcribe_file.py) | Transcribe a single audio file (`<= 35` s) |
| [python/transcribe_stream.py](python/transcribe_stream.py) | Stream decoded text deltas incrementally |
| [python/transcribe_batch.py](python/transcribe_batch.py) | Batch-transcribe 1 to 8 audio files |
| [python/transcribe_long_file.py](python/transcribe_long_file.py) | Pause-aware chunking for audio longer than 35 seconds |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### transcribe_file.py

Transcribe a single audio file (`<= 35` s) on PNPU (`PNPU v0.13.2`).

```bash
python examples/python/transcribe_file.py
```

Output:

```text
Duration:   4.38s
Language:   auto
Finish:     stop
Text:       This seems sensible because the Earth doesn't feel as if it's moving, does it?
```

### transcribe_stream.py

Stream decoded text deltas incrementally from a single audio file.

```bash
python examples/python/transcribe_stream.py
```

Output:

```text
 This seems sensible because the Earth doesn't feel as if it's moving, does it?
[Done] 4.38s | finish=stop | steps=21
```

### transcribe_batch.py

Batch-transcribe 1 to 8 audio files in a single call.

```bash
python examples/python/transcribe_batch.py
```

Output:

```text
--- sample_en.wav (4.38s) ---
This seems sensible because the Earth doesn't feel as if it's moving, does it?
--- sample_zh.wav (4.86s) ---
场景在金字塔上展示,不同的金字塔被点亮。
```

### transcribe_long_file.py

Pause-aware chunking for audio longer than 35 seconds.

```bash
python examples/python/transcribe_long_file.py
```

Output:

```text
[  0.00s -   4.38s] (chunk 1/1): This seems sensible because the Earth doesn't feel as if it's moving, does it?
```

## Reference

### Supported languages

All Python examples default to automatic language detection (**Auto mode**, by omitting `--language` / passing `language=None` in Python; note that `"auto"` and `""` are rejected by the SDK). To force a specific language, pass a language name or ISO-639-1 code below (case-insensitive):

| Value (`--language` / `language=`) | ISO-639-1 code |
| --- | --- |
| *(omitted)* / `None` (Auto mode) | — |
| Arabic | `ar` |
| Chinese | `zh` |
| Dutch | `nl` |
| English | `en` |
| French | `fr` |
| German | `de` |
| Greek | `el` |
| Italian | `it` |
| Japanese | `ja` |
| Korean | `ko` |
| Polish | `pl` |
| Portuguese | `pt` |
| Spanish | `es` |
| Vietnamese | `vi` |
