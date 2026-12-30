# Cohere-Transcribe-2.0-Nano SDK

On-device 14-language ASR SDK that loads encrypted `.pnpu` Cohere-Transcribe-2.0-Nano models on Qualcomm NPU via PNPU (`PNPU v0.13.2`).

## What's included

| Path | Content |
| --- | --- |
| `python/pandora_cohere_transcribe/` | Python package (`from pandora_cohere_transcribe import ASRModel`) |
| `include/` | C headers (`pandora_cohere_transcribe.h`, `pandora_runtime.h`) |
| `lib/` | Prebuilt native library (`libpandora_cohere_transcribe.so`) and `lib/pnpu/` DSP runtime libraries |
| `wheels/` | Shared `pandora-runtime` wheel |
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

with ASRModel.from_pretrained(
    "models/targets/pnpu/cohere-transcribe-2.0-nano-Q8_0.pnpu",
    mmproj_file="models/targets/pnpu/mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu",
) as model:
    result = model.transcribe("examples/assets/sample_en.wav")
    print(result.text, result.finish_reason)
```

## Documentation

- [Python API](PYTHON_API.md)
- [Runtime API](RUNTIME_API.md)
- [C ABI](../docs/C_ABI.md)
- [Examples](../examples/README.md)
- [Licensing](../LICENSING.md)
