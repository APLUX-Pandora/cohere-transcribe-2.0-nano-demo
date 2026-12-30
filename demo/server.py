#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pandora Cohere-Transcribe-2.0-Nano 3-Page Web Demo (FastAPI + PNPU)."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

DEMO_DIR = Path(__file__).resolve().parent
SDK_PYTHON = DEMO_DIR.parent / "sdk" / "python"
if str(SDK_PYTHON) not in sys.path:
    sys.path.insert(0, str(SDK_PYTHON))

from pandora_cohere_transcribe import (
    SUPPORTED_LANGUAGES,
    SUPPORTED_STYLES,
    ASRModel,
    PandoraASRError,
    TranscriptionResult,
)

STATIC_DIR = DEMO_DIR / "static"
MEDIA_DIR = DEMO_DIR / "media" / "multilingual"

_MODEL: Optional[ASRModel] = None
_MODEL_FILE_ARG: Optional[str] = None
_MMPROJ_FILE_ARG: Optional[str] = None
_ASYNC_INIT_ARG: bool = True
_LOAD_THREADS_ARG: int = 3


def _get_model() -> ASRModel:
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="ASR model is not loaded.")
    return _MODEL


def _decode_upload_to_pcm(raw: bytes, filename: str = "upload.wav") -> tuple[np.ndarray, int]:
    """Decode uploaded audio bytes (WAV/FLAC/OGG) into float32 mono/multi array + sample rate."""
    try:
        pcm, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        return np.ascontiguousarray(pcm, dtype=np.float32), int(sr)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode audio '{filename}': {exc}. Please upload WAV/FLAC/OGG PCM audio.",
        ) from exc


def _split_long_audio(pcm: np.ndarray, sr: int, max_window_s: float = 30.0) -> list[tuple[float, np.ndarray]]:
    """Application-side pause-aware chunking for audio exceeding 35s."""
    mono = pcm.mean(axis=1) if pcm.ndim == 2 else pcm
    total = len(mono)
    max_samples = int(max_window_s * sr)
    if total <= int(35.0 * sr):
        return [(0.0, np.ascontiguousarray(mono, dtype=np.float32))]

    win = max(1, int(0.05 * sr))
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


def _serialize_result(res: TranscriptionResult, wall_ms: float) -> dict[str, Any]:
    rtf = ((res.encoder_ms + res.decoder_ms) / 1000.0) / max(res.duration_s, 1e-6)
    return {
        "text": res.text,
        "language": res.language,
        "duration_s": round(res.duration_s, 3),
        "finish_reason": res.finish_reason,
        "encoder_ms": round(res.encoder_ms, 2),
        "decoder_ms": round(res.decoder_ms, 2),
        "decoder_steps": res.decoder_steps,
        "wall_ms": round(wall_ms, 2),
        "rtf": round(rtf, 4),
        "words": [],
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _MODEL
    assert _MODEL_FILE_ARG is not None and _MMPROJ_FILE_ARG is not None
    _MODEL = ASRModel.from_pretrained(
        _MODEL_FILE_ARG,
        mmproj_file=_MMPROJ_FILE_ARG,
        async_init=_ASYNC_INIT_ARG,
        load_threads=_LOAD_THREADS_ARG,
    )
    try:
        yield
    finally:
        if _MODEL is not None:
            _MODEL.close()
            _MODEL = None


app = FastAPI(title="Pandora Cohere-Transcribe-2.0-Nano Demo", lifespan=lifespan)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if MEDIA_DIR.is_dir():
    app.mount("/media/multilingual", StaticFiles(directory=str(MEDIA_DIR)), name="multilingual")


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/info")
async def api_info() -> dict[str, Any]:
    model = _get_model()
    return {
        "model": "Cohere-Transcribe-2.0-Nano",
        "backend": "PNPU",
        "model_file": str(model.model_file),
        "mmproj_file": str(model.mmproj_file),
        "supported_languages": list(SUPPORTED_LANGUAGES),
        "supported_styles": list(SUPPORTED_STYLES),
        "max_audio_s": model.max_audio_seconds,
        "max_batch_size": 8,
    }


@app.get("/api/samples")
async def api_samples() -> list[dict[str, Any]]:
    manifest = MEDIA_DIR / "manifest.json"
    if not manifest.is_file():
        return []
    items = json.loads(manifest.read_text(encoding="utf-8"))
    for item in items:
        item["audio_url"] = f"/media/multilingual/{item['file']}"
    return items


@app.post("/api/transcribe")
async def api_transcribe(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    language: Optional[str] = Form(default=None),
    style: str = Form(default="verbatim"),
) -> dict[str, Any]:
    model = _get_model()
    lang_arg = None if not language or language.strip() in ("", "auto") else language.strip()

    if sample_id:
        sample_path = MEDIA_DIR / f"sample_{sample_id}.wav"
        if not sample_path.is_file():
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")

        def _load_sample() -> tuple[np.ndarray, int]:
            data, rate = sf.read(str(sample_path), dtype="float32", always_2d=False)
            return np.ascontiguousarray(data, dtype=np.float32), int(rate)

        pcm, sr = await asyncio.to_thread(_load_sample)
    elif file is not None:
        raw = await file.read()
        pcm, sr = await asyncio.to_thread(_decode_upload_to_pcm, raw, file.filename or "audio.wav")
    else:
        raise HTTPException(status_code=400, detail="Provide either 'file' or 'sample_id'.")

    def _run_transcribe() -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = _split_long_audio(pcm, sr, max_window_s=30.0)
        if len(chunks) == 1:
            res = model.transcribe(
                chunks[0][1],
                sample_rate=sr,
                language=lang_arg,
                style=style,
            )
            return _serialize_result(res, (time.perf_counter() - t0) * 1000.0)

        all_texts: list[str] = []
        total_dur = 0.0
        total_enc = 0.0
        total_dec = 0.0
        total_steps = 0
        last_lang = lang_arg
        for _offset_s, chunk_pcm in chunks:
            r = model.transcribe(
                chunk_pcm,
                sample_rate=sr,
                language=lang_arg,
                style=style,
            )
            if r.text:
                all_texts.append(r.text)
            total_dur += r.duration_s
            total_enc += r.encoder_ms
            total_dec += r.decoder_ms
            total_steps += r.decoder_steps
            if r.language:
                last_lang = r.language

        wall_ms = (time.perf_counter() - t0) * 1000.0
        rtf = ((total_enc + total_dec) / 1000.0) / max(total_dur, 1e-6)
        return {
            "text": " ".join(all_texts),
            "language": last_lang,
            "duration_s": round(total_dur, 3),
            "finish_reason": "stop",
            "encoder_ms": round(total_enc, 2),
            "decoder_ms": round(total_dec, 2),
            "decoder_steps": total_steps,
            "wall_ms": round(wall_ms, 2),
            "rtf": round(rtf, 4),
            "chunks": len(chunks),
            "words": [],
        }

    try:
        return await asyncio.to_thread(_run_transcribe)
    except PandoraASRError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/transcribe/stream")
async def api_transcribe_stream(
    file: UploadFile = File(...),
    language: Optional[str] = Form(default=None),
    style: str = Form(default="verbatim"),
) -> StreamingResponse:
    model = _get_model()
    lang_arg = None if not language or language.strip() in ("", "auto") else language.strip()
    raw = await file.read()
    pcm, sr = await asyncio.to_thread(_decode_upload_to_pcm, raw, file.filename or "audio.wav")
    duration_s = (len(pcm) / float(sr)) if sr > 0 else 0.0

    def _event_gen():
        t0 = time.perf_counter()
        if duration_s > model.max_audio_seconds:
            err_payload = json.dumps(
                {
                    "type": "error",
                    "code": "audio_too_long",
                    "detail": (
                        f"Audio duration ({duration_s:.1f}s) exceeds streaming limit "
                        f"({model.max_audio_seconds:.0f}s)."
                    ),
                },
                ensure_ascii=False,
            )
            yield f"data: {err_payload}\n\n"
            return
        try:
            with model.transcribe_stream(
                pcm,
                sample_rate=sr,
                language=lang_arg,
                style=style,
            ) as stream:
                for chunk in stream:
                    payload = json.dumps({"type": "delta", "delta": chunk.delta}, ensure_ascii=False)
                    yield f"data: {payload}\n\n"
                res = stream.result
                done_payload = json.dumps(
                    {"type": "done", "result": _serialize_result(res, (time.perf_counter() - t0) * 1000.0)},
                    ensure_ascii=False,
                )
                yield f"data: {done_payload}\n\n"
        except Exception as exc:
            err_payload = json.dumps(
                {"type": "error", "code": "stream_error", "detail": str(exc)},
                ensure_ascii=False,
            )
            yield f"data: {err_payload}\n\n"

    return StreamingResponse(_event_gen(), media_type="text/event-stream")


@app.post("/api/transcribe/batch")
async def api_transcribe_batch(
    files: list[UploadFile] = File(...),
    language: Optional[str] = Form(default=None),
    style: str = Form(default="verbatim"),
) -> dict[str, Any]:
    model = _get_model()
    if not files or len(files) > 8:
        raise HTTPException(status_code=400, detail="Batch requires between 1 and 8 audio files.")
    lang_arg = None if not language or language.strip() in ("", "auto") else language.strip()

    pcms: list[np.ndarray] = []
    srs: list[int] = []
    names: list[str] = []
    for f in files:
        raw = await f.read()
        pcm, sr = await asyncio.to_thread(_decode_upload_to_pcm, raw, f.filename or "clip.wav")
        pcms.append(pcm)
        srs.append(sr)
        names.append(f.filename or "clip.wav")

    t0 = time.perf_counter()
    try:
        results = await asyncio.to_thread(
            model.transcribe_batch,
            pcms,
            sample_rates=srs,
            language=lang_arg,
            style=style,
        )
    except PandoraASRError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    wall_ms = (time.perf_counter() - t0) * 1000.0
    items = []
    for name, res in zip(names, results):
        d = _serialize_result(res, wall_ms / len(results))
        d["filename"] = name
        items.append(d)
    return {"count": len(items), "total_wall_ms": round(wall_ms, 2), "items": items}


def main() -> None:
    global _MODEL_FILE_ARG, _MMPROJ_FILE_ARG, _ASYNC_INIT_ARG, _LOAD_THREADS_ARG
    parser = argparse.ArgumentParser(description="Pandora Cohere-Transcribe-2.0-Nano Web Demo")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model-file", default=os.environ.get("PANDORA_MODEL_FILE"),
                        help="Encrypted .pnpu decoder model file (required)")
    parser.add_argument("--mmproj-file", default=os.environ.get("PANDORA_MMPROJ_FILE"),
                        help="Encrypted .pnpu audio encoder file (required)")
    parser.add_argument("--load-threads", type=int, default=3,
                        help="Parallel load threads for PNPU initialization (1..8, default: 3)")
    parser.add_argument("--no-async-init", action="store_true",
                        help="Disable parallel initialization")
    args = parser.parse_args()

    if not args.model_file or not args.mmproj_file:
        parser.error("Both --model-file and --mmproj-file are required.")

    _MODEL_FILE_ARG = args.model_file
    _MMPROJ_FILE_ARG = args.mmproj_file
    _ASYNC_INIT_ARG = not args.no_async_init
    _LOAD_THREADS_ARG = args.load_threads
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
