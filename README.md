# Cohere-Transcribe-2.0-Nano

<p align="center">
  <a href="https://huggingface.co/APLUX-Pandora/Cohere-Transcribe-2.0-Nano"><img src="https://img.shields.io/badge/Hugging%20Face-COHERE--TRANSCRIBE--2.0--NANO-E3B800?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E&amp;labelColor=555555" alt="Hugging Face: Cohere-Transcribe-2.0-Nano"></a>
  <a href="https://github.com/APLUX-Pandora/cohere-transcribe-2.0-nano-demo"><img src="https://img.shields.io/badge/GitHub-COHERE--TRANSCRIBE--2.0--NANO-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=555555" alt="GitHub: Cohere-Transcribe-2.0-Nano"></a>
</p>

On-device 14-language Automatic Speech Recognition with native word-level timestamps and verbatim/clean style control running on Qualcomm Hexagon NPU.

Based on [Cohere-Transcribe-2.0-Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).

**Demo recording:** reserved for a post-release recording.

## 1. Install

Clone the Demo and enter its root directory:

```bash
git clone https://github.com/APLUX-Pandora/cohere-transcribe-2.0-nano-demo.git
cd cohere-transcribe-2.0-nano-demo
```

### Prepare the device

Use a compatible Linux device with Aidlux LMS and the required drivers, DSP firmware and BSP/FastRPC support. The SDK includes its QNN runtime libraries; no separate QNN installation or path configuration is required.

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

Download the shared files and one device target. The commands below use QCS8550; for another device, use the folder in the [targets table](docs/MODEL_SETUP.md#targets).

For a private model, run `hf auth login` first.

```bash
hf download APLUX-Pandora/Cohere-Transcribe-2.0-Nano --local-dir models --exclude "targets/*" --exclude "media/*" --exclude README.md --exclude .gitattributes
hf download APLUX-Pandora/Cohere-Transcribe-2.0-Nano --local-dir models --include "targets/qcs8550_qnn248/*"
```

## 3. Run the Web Demo

```bash
bash demo/run.sh --port 8080
```

Open `http://<device-ip>:8080/` and upload or record audio to transcribe across Live, Multilingual, and Batch views. Stop it with `Ctrl+C`. See the [Web Demo guide](demo/README.md).

## 4. Python Usage

In the same environment, from the Demo root:

```python
from pandora_cohere_transcribe import ASRModel

with ASRModel.from_pretrained("models") as model:
    result = model.transcribe("examples/assets/sample_en.wav")
    print(result.text, result.finish_reason)
```

More in the [Python API](sdk/PYTHON_API.md) and [examples](examples/README.md).

## Documentation

- [Model setup](docs/MODEL_SETUP.md): device requirements, targets, download and folder layout
- [Python API](sdk/PYTHON_API.md): every public class, method and parameter
- [Runtime API](sdk/RUNTIME_API.md): optional CPU affinity, QNN performance mode, priority and NPU device settings
- [C ABI](docs/C_ABI.md): native integration
- [Examples](examples/README.md): runnable Python and C examples
- [Web Demo](demo/README.md): starting, configuring and stopping the Web Demo

## License

See [LICENSING.md](LICENSING.md), [NOTICE](NOTICE) and [LICENSES](LICENSES/).
