#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stream decoded tokens incrementally from a single audio file."""

import argparse
from pathlib import Path

from pandora_cohere_transcribe import ASRModel

DEFAULT_AUDIO = Path(__file__).resolve().parents[1] / "assets" / "sample_en.wav"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audio",
        nargs="?",
        type=Path,
        default=DEFAULT_AUDIO,
        help="Path to audio file (<=35s, default: examples/assets/sample_en.wav)",
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="Path to model directory (default: ./models)")
    parser.add_argument("--language", type=str, default=None, help="Language name (default: auto-detect)")
    parser.add_argument("--style", choices=["verbatim", "clean"], default="verbatim")
    args = parser.parse_args()

    with ASRModel.from_pretrained(args.model_dir) as model:
        with model.transcribe_stream(args.audio, language=args.language, style=args.style) as stream:
            for chunk in stream:
                print(chunk.delta, end="", flush=True)
            print()
            res = stream.result
            print(f"[Done] {res.duration_s:.2f}s | bucket={res.bucket_s}s | words={len(res.words)}")


if __name__ == "__main__":
    main()
