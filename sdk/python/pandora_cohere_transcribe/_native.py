# SPDX-License-Identifier: Apache-2.0
"""Low-level ctypes bindings for libpandora_cohere_transcribe.so."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

from .errors import (
    AudioTooLongError,
    BackendError,
    CancelledError,
    InvalidInputError,
    ModelLoadError,
    PandoraASRError,
    UnsupportedFeatureError,
)

PCT_OK = 0
PCT_ERR_INVALID_ARG = 1
PCT_ERR_UNSUPPORTED = 2
PCT_ERR_AUDIO_TOO_LONG = 3
PCT_ERR_MODEL_LOAD = 4
PCT_ERR_BACKEND = 5
PCT_ERR_CANCELLED = 6
PCT_ERR_INTERNAL = 7

PCT_MAX_BATCH_SIZE = 8
PCT_MAX_AUDIO_SECONDS = 35.0


class PctError(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_int),
        ("message", ctypes.c_char_p),
    ]


class PctAudioInput(ctypes.Structure):
    _fields_ = [
        ("pcm", ctypes.POINTER(ctypes.c_float)),
        ("num_frames", ctypes.c_size_t),
        ("sample_rate", ctypes.c_uint32),
        ("num_channels", ctypes.c_uint32),
    ]


class PctOptions(ctypes.Structure):
    _fields_ = [
        ("language", ctypes.c_char_p),
        ("style", ctypes.c_char_p),
        ("timestamps", ctypes.c_int32),
        ("channel", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_uint32),
    ]


class PctWordTimestamp(ctypes.Structure):
    _fields_ = [
        ("word", ctypes.c_char_p),
        ("start_s", ctypes.c_double),
        ("end_s", ctypes.c_double),
    ]


class PctResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("language", ctypes.c_char_p),
        ("duration_s", ctypes.c_double),
        ("finish_reason", ctypes.c_char_p),
        ("words", ctypes.POINTER(PctWordTimestamp)),
        ("num_words", ctypes.c_size_t),
        ("bucket_s", ctypes.c_int32),
        ("encoder_ms", ctypes.c_double),
        ("decoder_ms", ctypes.c_double),
        ("decoder_steps", ctypes.c_uint32),
    ]


PCT_STREAM_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_void_p,
)

_LIB: Optional[ctypes.CDLL] = None


def _resolve_library_path() -> Path:
    env_path = os.environ.get("PANDORA_COHERE_TRANSCRIBE_LIB")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise ModelLoadError(
            f"PANDORA_COHERE_TRANSCRIBE_LIB does not exist: {env_path}"
        )

    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "_lib" / "libpandora_cohere_transcribe.so",
        pkg_dir.parent.parent / "lib" / "libpandora_cohere_transcribe.so",
        pkg_dir / "libpandora_cohere_transcribe.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    searched = ", ".join(str(c) for c in candidates)
    raise ModelLoadError(
        f"Cannot locate libpandora_cohere_transcribe.so (searched: {searched})"
    )


DEFAULT_MODEL_NAME = "Cohere-Transcribe-2.0-Nano"


def discover_model_dir(model_dir: Optional[str | os.PathLike[str]] = None) -> Path:
    """Resolve the Cohere-Transcribe-2.0-Nano model directory."""
    if model_dir is not None:
        p = Path(model_dir).expanduser().resolve()
        if (p / "models.json").is_file():
            return p
        if (p / DEFAULT_MODEL_NAME / "models.json").is_file():
            return p / DEFAULT_MODEL_NAME
        raise ModelLoadError(f"Model directory does not contain models.json: {p}")

    candidates: list[Path] = []
    env_dir = os.environ.get("PANDORA_MODEL_DIR")
    if env_dir:
        p = Path(env_dir).expanduser()
        candidates.extend([p, p / DEFAULT_MODEL_NAME])

    cwd = Path.cwd()
    candidates.extend([
        cwd / "models",
        cwd / "models" / DEFAULT_MODEL_NAME,
        cwd / DEFAULT_MODEL_NAME,
    ])

    for cand in candidates:
        if (cand / "models.json").is_file():
            return cand.resolve()

    searched = ", ".join(str(c) for c in candidates)
    raise ModelLoadError(
        f"Could not find models.json. Pass model_dir explicitly or set PANDORA_MODEL_DIR. (Searched: {searched})"
    )


def _preload_runtime_library() -> None:
    try:
        import pandora_runtime._native as rt_native  # type: ignore
    except ImportError as exc:
        raise ModelLoadError(
            "pandora-runtime is not installed. Install sdk/wheels/pandora_runtime-*.whl first."
        ) from exc
    rt_so = Path(rt_native.__file__).with_name("libpandora_runtime.so.5")
    if not rt_so.is_file():
        raise ModelLoadError(f"pandora-runtime native library not found: {rt_so}")
    ctypes.CDLL(str(rt_so), mode=ctypes.RTLD_GLOBAL)


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    _preload_runtime_library()
    lib_path = _resolve_library_path()
    lib = ctypes.CDLL(str(lib_path))

    lib.pct_version.argtypes = []
    lib.pct_version.restype = ctypes.c_char_p

    lib.pct_default_options.argtypes = []
    lib.pct_default_options.restype = PctOptions

    lib.pct_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(PctError),
    ]
    lib.pct_create.restype = ctypes.c_int

    lib.pct_destroy.argtypes = [ctypes.c_void_p]
    lib.pct_destroy.restype = None

    lib.pct_transcribe.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(PctOptions),
        ctypes.POINTER(PctResult),
        ctypes.POINTER(PctError),
    ]
    lib.pct_transcribe.restype = ctypes.c_int

    lib.pct_transcribe_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(PctAudioInput),
        ctypes.c_size_t,
        ctypes.POINTER(PctOptions),
        ctypes.POINTER(PctResult),
        ctypes.POINTER(PctError),
    ]
    lib.pct_transcribe_batch.restype = ctypes.c_int

    lib.pct_transcribe_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(PctOptions),
        PCT_STREAM_CB,
        ctypes.c_void_p,
        ctypes.POINTER(PctResult),
        ctypes.POINTER(PctError),
    ]
    lib.pct_transcribe_stream.restype = ctypes.c_int

    lib.pct_supported_languages.argtypes = [ctypes.POINTER(ctypes.c_size_t)]
    lib.pct_supported_languages.restype = ctypes.POINTER(ctypes.c_char_p)

    lib.pct_result_free.argtypes = [ctypes.POINTER(PctResult)]
    lib.pct_result_free.restype = None

    lib.pct_error_free.argtypes = [ctypes.POINTER(PctError)]
    lib.pct_error_free.restype = None

    _LIB = lib
    return lib


def raise_for_status(lib: ctypes.CDLL, status: int, err: PctError) -> None:
    if status == PCT_OK:
        return
    msg = (
        err.message.decode("utf-8", errors="replace")
        if err.message
        else f"Native error code {status}"
    )
    lib.pct_error_free(ctypes.byref(err))

    if status == PCT_ERR_INVALID_ARG:
        raise InvalidInputError(msg)
    if status == PCT_ERR_UNSUPPORTED:
        raise UnsupportedFeatureError(msg)
    if status == PCT_ERR_AUDIO_TOO_LONG:
        raise AudioTooLongError(msg)
    if status == PCT_ERR_MODEL_LOAD:
        raise ModelLoadError(msg)
    if status == PCT_ERR_BACKEND:
        raise BackendError(msg)
    if status == PCT_ERR_CANCELLED:
        raise CancelledError(msg)
    raise PandoraASRError(msg)
