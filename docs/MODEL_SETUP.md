# Model setup

## Device requirements

- A compatible Linux device with Aidlux LMS (`sudo lms check` returns true), drivers, DSP firmware and BSP/FastRPC support.
- Python 3.10–3.12 in the Demo environment (see [Install](../README.md#1-install)).
- The SDK includes its QNN runtime libraries. Do not install QNN separately or set QNN paths.
- System package `libsndfile1` for audio decoding.

## Targets

Pick the folder for your device's SoC:

| SoC | Target folder |
| --- | --- |
| QCS8550 | `qcs8550_qnn248` |
| QCS9075 | `qcs9075_qnn248` |
| QCS8625 | `qcs8625_qnn248` |
| QCS8275 | `qcs8275_qnn248` |
| QCS6490 | `qcs6490_qnn248` |

## Download

From the Demo root, in the activated environment, download the shared resources once and then one target:

```bash
hf download APLUX-Pandora/Cohere-Transcribe-2.0-Nano --local-dir models --exclude "targets/*" --exclude "media/*" --exclude README.md --exclude .gitattributes
hf download APLUX-Pandora/Cohere-Transcribe-2.0-Nano --local-dir models --include "targets/<target-folder>/*"
```

Run `hf auth login` first if the repository is private. Keep one target per model folder: to switch devices, move the old `targets/` folder out or download into a new folder.

## Folder layout

After the download, `models/` looks like this:

```text
models/
├── models.json
├── SHA256SUMS
├── NOTICE
├── LICENSES/
├── tokenizer.json
├── alignment_tokenizer.json
├── mel_filters.bin
├── decoder_rope.bin
└── targets/
    └── qcs8550_qnn248/
        ├── audio_encoder.bin.aidem
        └── decoder.bin.aidem
```

The SDK reads `models.json`, checks that the shared resources and one complete target are present, and reports what is missing. `hf download` verifies each large file's checksum.

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| `No compatible target model found` | Download the target folder matching your device's SoC from the Targets table above. |
| `Model directory does not contain models.json` | Run the shared-files `hf download` command into `models/` or pass the model path to `ASRModel.from_pretrained(...)`. |
| AIDEM decryption or LMS authorization error | Run `sudo lms check` and confirm it returns `true`. |
| `Address already in use` when starting the Web Demo | Stop the existing server or pass another port via `bash demo/run.sh --port 8081`. |
