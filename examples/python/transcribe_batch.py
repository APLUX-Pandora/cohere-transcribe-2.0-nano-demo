#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Batch-transcribe 1 to 8 audio clips."""

import argparse
from pathlib import Path

from pandora_cohere_transcribe import ASRModel

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
DEFAULT_AUDIOS = [ASSETS_DIR / "sample_en.wav", ASSETS_DIR / "sample_zh.wav"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audios",
        nargs="*",
        type=Path,
        help="1 to 8 audio files (each <=35s, default: sample_en.wav and sample_zh.wav)",
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="Path to model directory (default: ./models)")
    parser.add_argument("--language", type=str, default=None, help="Language name (default: auto-detect)")
    parser.add_argument("--style", choices=["verbatim", "clean"], default="verbatim")
    args = parser.parse_args()

    audios = args.audios if args.audios else DEFAULT_AUDIOS
    with ASRModel.from_pretrained(args.model_dir) as model:
        results = model.transcribe_batch(audios, language=args.language, style=args.style)
        for path, res in zip(audios, results):
            print(f"--- {path.name} ({res.duration_s:.2f}s, bucket={res.bucket_s}s) ---")
            print(res.text)


if __name__ == "__main__":
    main()
