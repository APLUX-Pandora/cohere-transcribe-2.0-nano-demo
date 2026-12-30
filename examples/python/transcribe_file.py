#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Transcribe a single audio file (up to 35s) using the PNPU backend."""

import argparse
from pathlib import Path

from pandora_cohere_transcribe import ASRModel, SUPPORTED_LANGUAGES

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIO = Path(__file__).resolve().parents[1] / "assets" / "sample_en.wav"
DEFAULT_MODEL_FILE = REPO_ROOT / "models" / "targets" / "pnpu" / "cohere-transcribe-2.0-nano-Q8_0.pnpu"
DEFAULT_MMPROJ_FILE = REPO_ROOT / "models" / "targets" / "pnpu" / "mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audio",
        nargs="?",
        type=Path,
        default=DEFAULT_AUDIO,
        help="Path to audio file (<=35s, default: examples/assets/sample_en.wav)",
    )
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE, help="Path to encrypted .pnpu model file")
    parser.add_argument("--mmproj-file", type=Path, default=DEFAULT_MMPROJ_FILE, help="Path to encrypted .pnpu audio encoder file")
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help=f"Language name or ISO code (default: auto-detect). Supported: {', '.join(SUPPORTED_LANGUAGES)}",
    )
    parser.add_argument("--style", choices=["verbatim", "clean"], default="verbatim")
    args = parser.parse_args()

    with ASRModel.from_pretrained(
        args.model_file,
        mmproj_file=args.mmproj_file,
    ) as model:
        res = model.transcribe(
            args.audio,
            language=args.language,
            style=args.style,
        )
        print(f"Duration:   {res.duration_s:.2f}s")
        print(f"Language:   {res.language or 'auto'}")
        print(f"Finish:     {res.finish_reason}")
        print(f"Text:       {res.text}")


if __name__ == "__main__":
    main()
