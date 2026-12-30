# Model setup

## Device requirements

- A compatible Linux device with Aidlux LMS (`sudo lms check` returns true), drivers, DSP firmware and BSP/FastRPC support.
- Python 3.10–3.12 in the Demo environment (see [Install](../README.md#1-install)).
- The SDK includes its PNPU runtime libraries. Do not install separate NPU runtime libraries or set manual DSP paths.
- System package `libsndfile1` for audio decoding.

## Targets

A single encrypted `.pnpu` package pair (`targets/pnpu`) is shared across all supported SoCs:

| SoC | Target folder |
| --- | --- |
| QCS8550 | `targets/pnpu` |
| QCS9075 | `targets/pnpu` |
| QCS8625 | `targets/pnpu` |
| QCS8275 | `targets/pnpu` |

## Download

From the Demo root, in the activated environment, download the encrypted `.pnpu` model files:

```bash
hf download APLUX-Pandora/Cohere-Transcribe-2.0-Nano --local-dir models --include "targets/pnpu/*"
```

Run `hf auth login` first if the repository is private.

## Folder layout

After the download, `models/` looks like this:

```text
models/
└── targets/
    └── pnpu/
        ├── cohere-transcribe-2.0-nano-Q8_0.pnpu
        └── mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu
```

`hf download` verifies each large file's checksum. Pass both `.pnpu` file paths explicitly to `ASRModel.from_pretrained(model_file, mmproj_file=...)` or CLI `--model-file` / `--mmproj-file`.

## PNPU backend

The PNPU backend (`PNPU v0.13.2`) uses a single encrypted `.pnpu` model pair from `APLUX-Pandora/Cohere-Transcribe-2.0-Nano` (`targets/pnpu/`) shared across **QCS8550, QCS9075, QCS8625, and QCS8275**.

| File | Quantization | Role |
| --- | --- | --- |
| `targets/pnpu/cohere-transcribe-2.0-nano-Q8_0.pnpu` | `Q8_0` | Encrypted decoder |
| `targets/pnpu/mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu` | `Q8_0` | Encrypted audio encoder |

All `.pnpu` files are encrypted `.pnpu` model packages verified against live Aidlux LMS authorization at load time. Plaintext `.gguf` files and tampered packages are rejected.

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| `PNPU backend requires an encrypted .pnpu model package` | Download the official `.pnpu` files from `APLUX-Pandora/Cohere-Transcribe-2.0-Nano` (`targets/pnpu/`). Plaintext `.gguf` files are not accepted. |
| `PNPU model file not found` / `PNPU audio encoder file not found` | Run the `hf download` command above and verify the paths passed to `--model-file` and `--mmproj-file`. |
| `Model authorization rejected` | Run `sudo lms check` and confirm it returns `true`. |
| `Address already in use` when starting the Web Demo | Stop the existing server or pass another port via `--port 8081`. |
