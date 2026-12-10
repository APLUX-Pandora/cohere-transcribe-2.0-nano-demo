# Cohere-Transcribe-2.0-Nano SDK

On-device 14-language ASR SDK that loads encrypted Cohere-Transcribe-2.0-Nano AIDEM models on Qualcomm NPU and produces transcriptions with word-level timestamps.

## What's included

| Path | Content |
| --- | --- |
| `python/pandora_cohere_transcribe/` | Python package (`from pandora_cohere_transcribe import ASRModel`) |
| `include/` | C header |
| `lib/` | Prebuilt native library with its QNN runtime |
| `SHA256SUMS` | Checksums of the shipped files |

## Install

In your application's activated Python 3.10–3.12 environment, from the Demo root:

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
python -m pip install ./sdk
```

The device must pass `sudo lms check`. The SDK does not install LMS or drivers and does not download models; see [Get the model](../README.md#2-get-the-model).

## Usage

```python
from pandora_cohere_transcribe import ASRModel

with ASRModel.from_pretrained("models") as model:
    result = model.transcribe("examples/assets/sample_en.wav")
    print(result.text, result.finish_reason)
```

## Documentation

- [Python API](PYTHON_API.md)
- [Runtime API](RUNTIME_API.md)
- [C ABI](../docs/C_ABI.md)
- [Examples](../examples/README.md)
- [Licensing](../LICENSING.md)
