# Cohere-Transcribe-2.0-Nano

<p align="center">
  <a href="https://huggingface.co/APLUX-Pandora/Cohere-Transcribe-2.0-Nano"><img src="https://img.shields.io/badge/Hugging%20Face-COHERE--TRANSCRIBE--2.0--NANO-E3B800?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E&amp;labelColor=555555" alt="Hugging Face: Cohere-Transcribe-2.0-Nano"></a>
  <a href="https://github.com/APLUX-Pandora/cohere-transcribe-2.0-nano-demo"><img src="https://img.shields.io/badge/GitHub-COHERE--TRANSCRIBE--2.0--NANO-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=555555" alt="GitHub: Cohere-Transcribe-2.0-Nano"></a>
</p>

On-device 14-language Automatic Speech Recognition with verbatim/clean style control running on Qualcomm Hexagon NPU via PNPU (`PNPU v0.13.2`).

Based on [Cohere-Transcribe-2.0-Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).

**Demo recording:** reserved for a post-release recording.

## 1. Install

Clone the Demo and enter its root directory:

```bash
git clone https://github.com/APLUX-Pandora/cohere-transcribe-2.0-nano-demo.git
cd cohere-transcribe-2.0-nano-demo
```

### Prepare the device

Use a compatible Linux device with Aidlux LMS and the required drivers, DSP firmware and BSP/FastRPC support. The SDK includes its PNPU runtime libraries; no separate NPU runtime installation or path configuration is required.

Check the activation:

```bash
sudo lms check
```

Continue only when it returns true.

Install the system packages the Demo needs:

```bash
sudo apt install libsndfile1 python3-venv
```

### Install the Demo and SDK

Use Python 3.10–3.12. Create and activate the Demo environment, then install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the SDK, the Web Demo and the Hugging Face CLI. To use only the SDK in your own application, see the [SDK installation](sdk/README.md#install).

## 2. Get the model

A single encrypted `.pnpu` model package works across all supported devices (see the [targets table](docs/MODEL_SETUP.md#targets)). For a private model, run `hf auth login` first.

| File | Role |
| --- | --- |
| `targets/pnpu/cohere-transcribe-2.0-nano-Q8_0.pnpu` | Encrypted decoder (`Q8_0`) |
| `targets/pnpu/mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu` | Encrypted audio encoder (`Q8_0`) |

```bash
hf download APLUX-Pandora/Cohere-Transcribe-2.0-Nano --local-dir models --include "targets/pnpu/*"
```

## 3. Run the Web Demo

```bash
bash demo/run.sh \
  --model-file models/targets/pnpu/cohere-transcribe-2.0-nano-Q8_0.pnpu \
  --mmproj-file models/targets/pnpu/mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu \
  --port 8080
```

Open `http://<device-ip>:8080/` and upload or record audio to transcribe across Live, Multilingual, and Batch views. Stop it with `Ctrl+C`. See the [Web Demo guide](demo/README.md).

## 4. Python Usage

In the same environment, from the Demo root:

```python
from pandora_cohere_transcribe import ASRModel

with ASRModel.from_pretrained(
    "models/targets/pnpu/cohere-transcribe-2.0-nano-Q8_0.pnpu",
    mmproj_file="models/targets/pnpu/mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu",
) as model:
    result = model.transcribe("examples/assets/sample_en.wav")
    print(result.text, result.finish_reason)
```

More in the [Python API](sdk/PYTHON_API.md) and [examples](examples/README.md).

## Documentation

- [Model setup](docs/MODEL_SETUP.md): device requirements, targets, download and folder layout
- [Python API](sdk/PYTHON_API.md): every public class, method and parameter
- [Runtime API](sdk/RUNTIME_API.md): optional CPU affinity, PNPU performance mode and NPU device selection
- [C ABI](docs/C_ABI.md): native C99 interface
- [Examples](examples/README.md): Python examples
- [Web Demo](demo/README.md): FastAPI live, multilingual and batch web interface
- [SDK](sdk/README.md): standalone SDK installation and contents
- [Licensing](LICENSING.md): model, SDK and third-party license terms

## License

See [LICENSING.md](LICENSING.md), [NOTICE](NOTICE) and [LICENSES](LICENSES/).
