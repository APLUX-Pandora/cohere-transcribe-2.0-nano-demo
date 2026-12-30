# Python API

`pandora_cohere_transcribe` · On-device 14-language ASR SDK that loads encrypted `.pnpu` Cohere-Transcribe-2.0-Nano models on Qualcomm NPU via PNPU (`PNPU v0.13.2`).

## Quick start

```python
from pandora_cohere_transcribe import ASRModel

with ASRModel.from_pretrained(
    "models/targets/pnpu/cohere-transcribe-2.0-nano-Q8_0.pnpu",
    mmproj_file="models/targets/pnpu/mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu",
) as model:
    result = model.transcribe("examples/assets/sample_en.wav")
    print(result.text, result.finish_reason)
```

## API overview

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `ASRModel.from_pretrained` | `(model_file, *, mmproj_file, async_init=True, load_threads=3, runtime=None)` | `ASRModel` | Load encrypted `.pnpu` decoder and audio encoder files |
| `ASRModel.transcribe` | `(audio, *, sample_rate=None, language=None, style="verbatim", channel=None, max_new_tokens=None, prompt=None, hotwords=None)` | `TranscriptionResult` | Transcribe a single audio clip (up to 35.0 s) |
| `ASRModel.transcribe_batch` | `(audios, *, sample_rates=None, language=None, style="verbatim", channel=None, max_new_tokens=None, prompt=None, hotwords=None)` | `list[TranscriptionResult]` | Transcribe a batch of 1 to 8 clips |
| `ASRModel.transcribe_stream` | `(audio, *, sample_rate=None, language=None, style="verbatim", channel=None, max_new_tokens=None, prompt=None, hotwords=None)` | `TranscriptionStream` | Stream decoded text deltas incrementally |
| `ASRModel.close` | `()` | `None` | Release the model; safe to call twice |
| `ASRModel.model_file` | property | `Path` | Resolved encrypted `.pnpu` decoder path |
| `ASRModel.mmproj_file` | property | `Path` | Resolved encrypted `.pnpu` audio encoder path |
| `ASRModel.supported_languages` | property | `tuple[str, ...]` | Supported language names |
| `ASRModel.max_audio_seconds` | property | `float` | Maximum single-window clip duration (`35.0`) |
| `ASRModel.capabilities` | property | `dict[str, Any]` | Read-only snapshot of active backend and loading capabilities (`backend`, `model_format`, `async_init`, `load_threads`, `lms_authorized`, `max_audio_seconds`, `max_batch_size`, `supported_languages`) |
| `TranscriptionStream.cancel` | `()` | `None` | Request cooperative cancellation of an active stream |
| `TranscriptionStream.result` | property | `TranscriptionResult` | Final transcription result (waits until stream finishes) |

## Parameters

### `from_pretrained`

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `model_file` | `str \| Path` | required | Path to the encrypted `.pnpu` decoder package |
| `mmproj_file` | `str \| Path` | required | Path to the encrypted `.pnpu` audio encoder package |
| `async_init` | `bool` | `True` | Enable parallel initialization on PNPU |
| `load_threads` | `int` | `3` | Parallel load thread count (`1..8`) when `async_init=True` (effective value is `1` when `async_init=False`; active settings are reported in `model.capabilities`) |
| `runtime` | `Runtime \| None` | `None` | Optional Runtime configuration (`CpuOptions`, `PnpuOptions`). Passing incompatible runtime options raises `UnsupportedFeatureError` |

### `transcribe`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `audio` | `str \| Path \| bytes \| bytearray \| np.ndarray` | required | `<= 35.0` s | File path, WAV bytes, or floating-point 1D `(frames,)` / 2D `(frames, channels)` array (integer PCM arrays raise `InvalidInputError`) |
| `sample_rate` | `int \| None` | `None` | `> 0` Hz | Required when `audio` is a `numpy.ndarray`; ignored for files/WAV bytes |
| `language` | `str \| None` | `None` | `None` or one of [Supported languages](#supported-languages) (name or ISO-639-1 code) | `None` (default) enables automatic language detection (Auto mode); passing a supported language name or ISO-639-1 code (case-insensitive) forces that language. `""` and `"auto"` raise `InvalidInputError` |
| `style` | `str` | `"verbatim"` | `"verbatim"`, `"clean"` | Punctuated (`"verbatim"`) or normalized (`"clean"`) transcript |
| `channel` | `int \| None` | `None` | `>= 0` or `None` | `None` downmixes stereo to mono; integer selects one channel; `> 2` channels requires explicit `channel` |
| `max_new_tokens` | `int \| None` | `None` | `>= 1` or `None` (default `448`) | Maximum decoder steps |
| `prompt` | `str \| None` | `None` | unsupported | Passing any non-`None` value raises `UnsupportedFeatureError` |
| `hotwords` | `Sequence[str] \| None` | `None` | unsupported | Passing any non-empty sequence raises `UnsupportedFeatureError` |

### `transcribe_batch`

Accepts `audios` (1 to 8 items) and optional `sample_rates` (matching length when passing arrays), plus the same keyword options as `transcribe`.

### `transcribe_stream`

Accepts the same arguments as `transcribe` and returns a `TranscriptionStream` context manager / iterator yielding `TranscriptionChunk`.

### Supported languages

Pass `language=None` (default) for automatic language detection (**Auto mode**), or pass any of the 14 supported language names or ISO-639-1 codes below (case-insensitive; also exposed via `model.supported_languages`). Empty strings `""` and `"auto"` raise `InvalidInputError`.

| Value (`language`) | ISO-639-1 code | Mode / Language |
| --- | --- | --- |
| `None` (default) | — | Automatic language detection (Auto mode) |
| `"Arabic"` | `"ar"` | Arabic |
| `"Chinese"` | `"zh"` | Chinese |
| `"Dutch"` | `"nl"` | Dutch |
| `"English"` | `"en"` | English |
| `"French"` | `"fr"` | French |
| `"German"` | `"de"` | German |
| `"Greek"` | `"el"` | Greek |
| `"Italian"` | `"it"` | Italian |
| `"Japanese"` | `"ja"` | Japanese |
| `"Korean"` | `"ko"` | Korean |
| `"Polish"` | `"pl"` | Polish |
| `"Portuguese"` | `"pt"` | Portuguese |
| `"Spanish"` | `"es"` | Spanish |
| `"Vietnamese"` | `"vi"` | Vietnamese |

## Results and cleanup

### `TranscriptionResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | Full transcribed text |
| `language` | `str \| None` | Detected or requested language name |
| `duration_s` | `float` | Audio duration in seconds |
| `finish_reason` | `str` | `"stop"`, `"length"`, or `"cancelled"` |
| `is_complete` | `bool` | Read-only derived flag: `True` when `finish_reason == "stop"`, `False` when truncated by `max_new_tokens` or cancelled |
| `encoder_ms` | `float` | Encoder execution time in milliseconds |
| `decoder_ms` | `float` | Decoder execution time in milliseconds |
| `decoder_steps` | `int` | Number of autoregressive decoder steps |

### `TranscriptionChunk`

| Field | Type | Meaning |
| --- | --- | --- |
| `delta` | `str` | Incremental decoded text fragment |
| `language` | `str \| None` | Detected or requested language name |

### Errors

| Exception | When |
| --- | --- |
| `InvalidInputError` | Invalid audio type/file, integer PCM array, missing `sample_rate` for arrays, unsupported language/style, or invalid batch size |
| `UnsupportedFeatureError` | Passing non-`None` `prompt`, non-empty `hotwords`, incompatible Runtime options, or unavailable NPU device |
| `AudioTooLongError` | Single audio clip exceeds 35.0 seconds |
| `ModelLoadError` | Missing model files, plaintext `.gguf` rejected, tampered `.pnpu`, or LMS authorization failure |
| `BackendError` | NPU execution error |
| `CancelledError` | Stream cancelled before completion |

### Lifecycle

Load the model synchronously with `ASRModel.from_pretrained(...)` and release it with `close()` or a `with` block. Calling `close()` more than once is safe; calling inference methods after `close()` raises `PandoraASRError`. Returned results own their Python strings and are unaffected by later calls or `close()`. For streaming, iterate inside a `with model.transcribe_stream(...) as stream:` block; exiting early or calling `stream.cancel()` stops further decoding and releases resources.

```python
with ASRModel.from_pretrained(
    "models/targets/pnpu/cohere-transcribe-2.0-nano-Q8_0.pnpu",
    mmproj_file="models/targets/pnpu/mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu",
) as model:
    with model.transcribe_stream("examples/assets/sample_en.wav") as stream:
        for chunk in stream:
            print(chunk.delta, end="", flush=True)
        final = stream.result
```

## Advanced

For streaming, batching, and pause-based splitting of audio longer than 35 seconds, see the [examples](../examples/README.md). For optional CPU affinity, PNPU performance mode, and NPU device selection, see [Runtime](RUNTIME_API.md).
