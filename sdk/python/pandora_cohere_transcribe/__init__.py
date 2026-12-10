# SPDX-License-Identifier: Apache-2.0
"""Pandora Cohere-Transcribe-2.0-Nano Python SDK."""

from ._native import discover_model_dir
from ._runtime import CpuOptions, QnnOptions, Runtime, RuntimeNativeError
from .errors import (
    AudioTooLongError,
    BackendError,
    CancelledError,
    InvalidInputError,
    ModelLoadError,
    PandoraASRError,
    UnsupportedFeatureError,
)
from .model import (
    SUPPORTED_LANGUAGES,
    SUPPORTED_STYLES,
    ASRModel,
    TranscriptionChunk,
    TranscriptionResult,
    TranscriptionStream,
    WordTimestamp,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ASRModel",
    "Runtime",
    "CpuOptions",
    "QnnOptions",
    "RuntimeNativeError",
    "TranscriptionChunk",
    "TranscriptionResult",
    "TranscriptionStream",
    "WordTimestamp",
    "SUPPORTED_LANGUAGES",
    "SUPPORTED_STYLES",
    "discover_model_dir",
    "PandoraASRError",
    "InvalidInputError",
    "UnsupportedFeatureError",
    "AudioTooLongError",
    "ModelLoadError",
    "BackendError",
    "CancelledError",
]
