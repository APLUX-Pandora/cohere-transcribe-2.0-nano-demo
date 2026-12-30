#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Transcribe audio longer than 35 seconds using application-side pause splitting."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from pandora_cohere_transcribe import ASRModel, SUPPORTED_LANGUAGES

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIO = Path(__file__).resolve().parents[1] / "assets" / "sample_en.wav"
DEFAULT_MODEL_FILE = REPO_ROOT / "models" / "targets" / "pnpu" / "cohere-transcribe-2.0-nano-Q8_0.pnpu"
DEFAULT_MMPROJ_FILE = REPO_ROOT / "models" / "targets" / "pnpu" / "mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu"


def split_audio_at_pauses(pcm: np.ndarray, sr: int, max_window_s: float = 30.0) -> list[tuple[float, np.ndarray]]:
    """Split mono audio into chunks <= max_window_s at low-energy boundaries."""
    mono = pcm.mean(axis=1) if pcm.ndim == 2 else pcm
    total = len(mono)
    max_samples = int(max_window_s * sr)
    if total <= max_samples:
        return [(0.0, np.ascontiguousarray(mono, dtype=np.float32))]

    win = int(0.05 * sr)
    chunks: list[tuple[float, np.ndarray]] = []
    start = 0
    while start < total:
        end = min(start + max_samples, total)
        if end < total:
            search_lo = max(start + int(10.0 * sr), end - int(5.0 * sr))
            best_pos = end
            best_rms = float("inf")
            for pos in range(search_lo, end - win, win):
                rms = float(np.sqrt(np.mean(mono[pos : pos + win] ** 2)))
                if rms < best_rms:
                    best_rms = rms
                    best_pos = pos + win // 2
            end = best_pos
        chunks.append((start / sr, np.ascontiguousarray(mono[start:end], dtype=np.float32)))
        start = end
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audio",
        nargs="?",
        type=Path,
        default=DEFAULT_AUDIO,
        help="Path to audio file (default: examples/assets/sample_en.wav)",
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

    pcm, sr = sf.read(str(args.audio), dtype="float32", always_2d=False)
    chunks = split_audio_at_pauses(pcm, sr, max_window_s=30.0)

    with ASRModel.from_pretrained(
        args.model_file,
        mmproj_file=args.mmproj_file,
    ) as model:
        for idx, (offset_s, chunk_pcm) in enumerate(chunks, 1):
            res = model.transcribe(chunk_pcm, sample_rate=sr, language=args.language, style=args.style)
            print(f"[{offset_s:6.2f}s - {offset_s + res.duration_s:6.2f}s] (chunk {idx}/{len(chunks)}): {res.text}")


if __name__ == "__main__":
    main()
