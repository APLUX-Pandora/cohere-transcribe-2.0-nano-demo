# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/transcribe_file.py](python/transcribe_file.py) | Single-file transcription with word-level timestamps |
| [python/transcribe_stream.py](python/transcribe_stream.py) | Incremental streaming transcription |
| [python/transcribe_batch.py](python/transcribe_batch.py) | Batch transcription of 1 to 8 clips |
| [python/transcribe_long_file.py](python/transcribe_long_file.py) | Pause-based splitting for audio longer than 35 seconds |
| [c/transcribe_file.c](c/transcribe_file.c) | Minimal C99 example calling the native C ABI |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### transcribe_file.py

Transcribe a single audio clip (default: `examples/assets/sample_en.wav`) and print word-level timestamps.

```bash
python examples/python/transcribe_file.py
```

| Option | Default | Effect |
| --- | --- | --- |
| `audio` | `examples/assets/sample_en.wav` | Audio file path (`<= 35` s) |
| `--model-dir` | `./models` | Model folder path |
| `--language` | `None` | Language name or code (omit for auto-detect) |
| `--style` | `verbatim` | `verbatim` or `clean` |
| `--no-timestamps` | off | Skip word-level timestamp alignment |

Output:

```text
Duration:   4.38s (bucket=10s)
Language:   auto
Finish:     stop
Text:       This seems sensible because the Earth doesn't feel as if it's moving, does it?
Words (14):
  [  0.18s -   0.31s] This
  [  0.31s -   0.59s] seems
  [  0.59s -   1.10s] sensible
  [  1.15s -   1.48s] because
  [  1.48s -   1.85s] the
  [  1.85s -   2.11s] Earth
  [  2.11s -   2.58s] doesn't
  [  2.58s -   2.70s] feel
  [  2.70s -   2.95s] as
  [  2.95s -   3.35s] if
  [  3.35s -   3.71s] it's
  [  3.71s -   3.88s] moving,
  [  3.88s -   3.95s] does
  [  3.95s -   4.02s] it?
```

### transcribe_stream.py

Stream decoded tokens incrementally from a single audio clip.

```bash
python examples/python/transcribe_stream.py
```

Output:

```text
 This seems sensible because the Earth doesn't feel as if it's moving, does it?
[Done] 4.38s | bucket=10s | words=14
```

### transcribe_batch.py

Batch-transcribe up to 8 clips (default: `sample_en.wav` and `sample_zh.wav`).

```bash
python examples/python/transcribe_batch.py
```

Output:

```text
--- sample_en.wav (4.38s, bucket=10s) ---
This seems sensible because the Earth doesn't feel as if it's moving, does it?
--- sample_zh.wav (4.86s, bucket=10s) ---
场景在金字塔上展示,不同的金字塔被点亮。
```

### transcribe_long_file.py

Split audio longer than 35 seconds at low-energy pauses and transcribe each chunk.

```bash
python examples/python/transcribe_long_file.py
```

Output:

```text
[  0.00s -   4.38s] (chunk 1/1): This seems sensible because the Earth doesn't feel as if it's moving, does it?
```

## C example

### transcribe_file.c

Build and run the minimal C99 client against the prebuilt library in `sdk/`.

Build against the headers and prebuilt library in `sdk/`:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -Wall -Wextra -Werror -I sdk/include examples/c/transcribe_file.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lpandora_cohere_transcribe -Wl,-rpath,'$ORIGIN/../../sdk/lib' -o examples/c/transcribe_file
examples/c/transcribe_file models examples/assets/sample_en.wav
```

Output:

```text
Language:
Text: This seems sensible because the Earth doesn't feel as if it's moving, does it?
Words: 14
```

See [C ABI](../docs/C_ABI.md) for ownership and error handling.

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
