# Python API

`pandora_cohere_transcribe` · On-device 14-language ASR SDK that loads encrypted Cohere-Transcribe-2.0-Nano AIDEM models on Qualcomm NPU and produces transcriptions with word-level timestamps.

## Quick start

```python
from pandora_cohere_transcribe import ASRModel

with ASRModel.from_pretrained("models") as model:
    result = model.transcribe("examples/assets/sample_en.wav")
    print(result.text, result.finish_reason)
```

## API overview

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `ASRModel.from_pretrained` | `(model_dir=None, *, runtime=None)` | `ASRModel` | Load a model folder |
| `ASRModel.transcribe` | `(audio, *, sample_rate=None, language=None, style="verbatim", timestamps=True, channel=None, max_new_tokens=None, prompt=None, hotwords=None)` | `TranscriptionResult` | Transcribe a single audio clip (up to 35.0 s) |
| `ASRModel.transcribe_batch` | `(audios, *, sample_rates=None, language=None, style="verbatim", timestamps=True, channel=None, max_new_tokens=None, prompt=None, hotwords=None)` | `list[TranscriptionResult]` | Transcribe a batch of 1 to 8 clips |
| `ASRModel.transcribe_stream` | `(audio, *, sample_rate=None, language=None, style="verbatim", timestamps=True, channel=None, max_new_tokens=None, prompt=None, hotwords=None)` | `TranscriptionStream` | Stream decoded text deltas incrementally |
| `ASRModel.close` | `()` | `None` | Release the model; safe to call twice |
| `ASRModel.model_dir` | property | `Path` | Resolved model directory |
| `ASRModel.supported_languages` | property | `tuple[str, ...]` | Supported language names |
| `ASRModel.max_audio_seconds` | property | `float` | Maximum single-window clip duration (`35.0`) |
| `TranscriptionStream.cancel` | `()` | `None` | Request cooperative cancellation of an active stream |
| `TranscriptionStream.result` | property | `TranscriptionResult` | Final transcription result (waits until stream finishes) |
| `discover_model_dir` | `(model_dir=None)` | `Path` | Locate a model directory containing `models.json` |

## Parameters

### `transcribe`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `audio` | `str \| Path \| bytes \| bytearray \| np.ndarray` | required | `<= 35.0` s | File path, WAV bytes, or 1D `(frames,)` / 2D `(frames, channels)` array |
| `sample_rate` | `int \| None` | `None` | `> 0` Hz | Required when `audio` is a `numpy.ndarray`; ignored for files/WAV bytes |
| `language` | `str \| None` | `None` | `None` or one of [Supported languages](#supported-languages) (name or ISO-639-1 code) | `None` (default) enables automatic language detection (Auto mode); passing a supported language name or ISO-639-1 code (case-insensitive) forces that language. `""` and `"auto"` raise `InvalidInputError` |
| `style` | `str` | `"verbatim"` | `"verbatim"`, `"clean"` | Punctuated (`"verbatim"`) or normalized (`"clean"`) transcript |
| `timestamps` | `bool` | `True` | `True` / `False` | Compute word-level timestamps via native alignment |
| `channel` | `int \| None` | `None` | `>= 0` or `None` | `None` downmixes to mono; integer selects one channel |
| `max_new_tokens` | `int \| None` | `None` | `>= 1` or `None` (default `448`) | Maximum decoder steps |
| `prompt` | `str \| None` | `None` | unsupported | Passing any non-`None` value raises `UnsupportedFeatureError` |
| `hotwords` | `Sequence[str] \| None` | `None` | unsupported | Passing any non-`None` value raises `UnsupportedFeatureError` |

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
| `words` | `list[WordTimestamp]` | Word-level timestamps (`word`, `start_s`, `end_s`); empty when `timestamps=False` |
| `bucket_s` | `int` | Selected encoder bucket (`10`, `20`, or `35`) |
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
| `InvalidInputError` | Invalid audio type/file, missing `sample_rate` for arrays, unsupported language/style, or invalid batch size |
| `UnsupportedFeatureError` | Passing non-`None` `prompt` or `hotwords` |
| `AudioTooLongError` | Single audio clip exceeds 35.0 seconds |
| `ModelLoadError` | Missing model files, incompatible SoC target, or AIDEM/LMS load failure |
| `BackendError` | QNN HTP execution error |
| `CancelledError` | Stream cancelled before completion |

### Lifecycle

Load the model synchronously with `ASRModel.from_pretrained(...)` and release it with `close()` or a `with` block. Calling `close()` more than once is safe; calling inference methods after `close()` raises `PandoraASRError`. Returned results own their Python strings and lists and are unaffected by later calls or `close()`. For streaming, iterate inside a `with model.transcribe_stream(...) as stream:` block; exiting early or calling `stream.cancel()` stops further decoding and releases resources.

```python
with ASRModel.from_pretrained("models") as model:
    with model.transcribe_stream("examples/assets/sample_en.wav") as stream:
        for chunk in stream:
            print(chunk.delta, end="", flush=True)
        final = stream.result
```

## Advanced

For streaming, batching, and pause-based splitting of audio longer than 35 seconds, see the [examples](../examples/README.md). For optional CPU affinity, QNN performance mode, priority, and NPU device selection, see [Runtime](RUNTIME_API.md).
