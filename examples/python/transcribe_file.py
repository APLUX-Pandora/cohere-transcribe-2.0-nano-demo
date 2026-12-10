#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Transcribe a single audio file (up to 35s) with word-level timestamps."""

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
    parser.add_argument("--no-timestamps", action="store_true", help="Disable word-level timestamps")
    args = parser.parse_args()

    with ASRModel.from_pretrained(args.model_dir) as model:
        res = model.transcribe(
            args.audio,
            language=args.language,
            style=args.style,
            timestamps=not args.no_timestamps,
        )
        print(f"Duration:   {res.duration_s:.2f}s (bucket={res.bucket_s}s)")
        print(f"Language:   {res.language or 'auto'}")
        print(f"Finish:     {res.finish_reason}")
        print(f"Text:       {res.text}")
        if res.words:
            print(f"Words ({len(res.words)}):")
            for w in res.words:
                print(f"  [{w.start_s:6.2f}s - {w.end_s:6.2f}s] {w.word}")


if __name__ == "__main__":
    main()
