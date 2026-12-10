# SPDX-License-Identifier: Apache-2.0
"""High-level Python API for Pandora Cohere-Transcribe-2.0-Nano ASR."""

from __future__ import annotations

import ctypes
import io
import os
import queue
import threading
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence, Union

import numpy as np

from ._native import (
    PCT_MAX_AUDIO_SECONDS,
    PCT_MAX_BATCH_SIZE,
    PCT_OK,
    PCT_STREAM_CB,
    PctAudioInput,
    PctError,
    PctOptions,
    PctResult,
    get_lib,
    raise_for_status,
)
from ._native import discover_model_dir
from ._runtime import Runtime
from .errors import (
    CancelledError,
    InvalidInputError,
    PandoraASRError,
    UnsupportedFeatureError,
)

SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "Arabic",
    "Chinese",
    "Dutch",
    "English",
    "French",
    "German",
    "Greek",
    "Italian",
    "Japanese",
    "Korean",
    "Polish",
    "Portuguese",
    "Spanish",
    "Vietnamese",
)

SUPPORTED_STYLES: tuple[str, ...] = ("verbatim", "clean")

_LANG_LOOKUP: dict[str, str] = {
    "arabic": "Arabic", "ar": "Arabic",
    "chinese": "Chinese", "zh": "Chinese", "mandarin": "Chinese",
    "dutch": "Dutch", "nl": "Dutch",
    "english": "English", "en": "English",
    "french": "French", "fr": "French",
    "german": "German", "de": "German",
    "greek": "Greek", "el": "Greek",
    "italian": "Italian", "it": "Italian",
    "japanese": "Japanese", "ja": "Japanese",
    "korean": "Korean", "ko": "Korean",
    "polish": "Polish", "pl": "Polish",
    "portuguese": "Portuguese", "pt": "Portuguese",
    "spanish": "Spanish", "es": "Spanish",
    "vietnamese": "Vietnamese", "vi": "Vietnamese",
}

AudioInput = Union[str, os.PathLike[str], bytes, bytearray, np.ndarray]


@dataclass(frozen=True)
class WordTimestamp:
    """Word-level timestamp in seconds relative to clip start."""

    word: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class TranscriptionResult:
    """Result returned by `ASRModel.transcribe` and `TranscriptionStream.result`."""

    text: str
    language: Optional[str]
    duration_s: float
    finish_reason: str = "stop"
    words: list[WordTimestamp] = field(default_factory=list)
    bucket_s: int = 10
    encoder_ms: float = 0.0
    decoder_ms: float = 0.0
    decoder_steps: int = 0

    @property
    def is_complete(self) -> bool:
        """Read-only flag: True when decoding ended normally (`finish_reason == "stop"`)."""
        return self.finish_reason == "stop"


@dataclass(frozen=True)
class TranscriptionChunk:
    """Incremental text delta yielded by `ASRModel.transcribe_stream`."""

    delta: str
    language: Optional[str] = None


def _normalize_language(language: Optional[str]) -> Optional[str]:
    if language is None:
        return None
    if not isinstance(language, str):
        raise InvalidInputError(f"language must be str or None, got {type(language).__name__}")
    key = language.strip().lower()
    if key == "" or key == "auto":
        raise InvalidInputError(
            "Pass language=None for automatic language detection; "
            "empty string and 'auto' are not valid language names."
        )
    if key not in _LANG_LOOKUP:
        raise InvalidInputError(
            f"Unsupported language '{language}'. "
            f"Supported languages: {', '.join(SUPPORTED_LANGUAGES)}"
        )
    return _LANG_LOOKUP[key]


def _normalize_style(style: Optional[str]) -> str:
    if style is None:
        return "verbatim"
    if not isinstance(style, str):
        raise InvalidInputError(f"style must be str or None, got {type(style).__name__}")
    s = style.strip().lower()
    if s not in SUPPORTED_STYLES:
        raise InvalidInputError(
            f"Unsupported style '{style}'. Supported styles: {', '.join(SUPPORTED_STYLES)}"
        )
    return s


def _load_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf  # type: ignore

        pcm, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return np.ascontiguousarray(pcm, dtype=np.float32), int(sr)
    except ImportError:
        pass
    except Exception:
        pass

    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            sr = wf.getframerate()
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())

        if sr <= 0 or nch <= 0:
            raise InvalidInputError(
                f"Invalid WAV header: sample_rate={sr}, channels={nch}"
            )

        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise InvalidInputError(f"Unsupported WAV sample width: {sw} bytes")

        arr = arr.reshape(-1, nch if nch > 1 else 1)
    except InvalidInputError:
        raise
    except (wave.Error, EOFError, ValueError) as exc:
        raise InvalidInputError(f"Failed to decode WAV audio: {exc}") from exc

    return np.ascontiguousarray(arr, dtype=np.float32), int(sr)


def _decode_audio(
    audio: AudioInput,
    sample_rate: Optional[int] = None,
) -> tuple[np.ndarray, int, int]:
    if isinstance(audio, (str, os.PathLike)):
        p = Path(audio)
        if not p.is_file():
            raise InvalidInputError(f"Audio file not found: {p}")
        try:
            import soundfile as sf  # type: ignore

            pcm, sr = sf.read(str(p), dtype="float32", always_2d=True)
            pcm = np.ascontiguousarray(pcm, dtype=np.float32)
            return pcm, int(sr), int(pcm.shape[1])
        except ImportError:
            pcm, sr = _load_wav_bytes(p.read_bytes())
            return pcm, sr, int(pcm.shape[1])
        except Exception as exc:
            if p.suffix.lower() == ".wav":
                pcm, sr = _load_wav_bytes(p.read_bytes())
                return pcm, sr, int(pcm.shape[1])
            raise InvalidInputError(f"Failed to read audio file '{p}': {exc}") from exc

    if isinstance(audio, (bytes, bytearray)):
        pcm, sr = _load_wav_bytes(bytes(audio))
        return pcm, sr, int(pcm.shape[1])

    if isinstance(audio, np.ndarray):
        if sample_rate is None or sample_rate <= 0:
            raise InvalidInputError(
                "sample_rate (positive int) is required when passing a NumPy array."
            )
        arr = audio
        if arr.ndim == 1:
            arr = arr[:, None]
        elif arr.ndim != 2:
            raise InvalidInputError(
                f"Audio NumPy array must be 1D (frames,) or 2D (frames, channels), got shape {arr.shape}"
            )
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), abs(info.max)))
            arr = arr.astype(np.float32) / scale
        else:
            arr = arr.astype(np.float32, copy=False)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        return arr, int(sample_rate), int(arr.shape[1])

    raise InvalidInputError(
        f"Unsupported audio input type '{type(audio).__name__}'. "
        "Expected path, WAV bytes, or numpy.ndarray."
    )


def _build_options(
    lib: ctypes.CDLL,
    *,
    language: Optional[str],
    style: Optional[str],
    timestamps: bool,
    channel: Optional[int],
    max_new_tokens: Optional[int],
    prompt: Optional[str],
    hotwords: Optional[Sequence[str]],
) -> tuple[PctOptions, list[bytes]]:
    if prompt is not None:
        raise UnsupportedFeatureError(
            "Cohere-Transcribe-2.0-Nano does not support custom text prompts."
        )
    if hotwords is not None:
        raise UnsupportedFeatureError(
            "Cohere-Transcribe-2.0-Nano does not support hotword biasing."
        )

    norm_lang = _normalize_language(language)
    norm_style = _normalize_style(style)

    opts = lib.pct_default_options()
    keepalive: list[bytes] = []

    if norm_lang is not None:
        b = norm_lang.encode("utf-8")
        keepalive.append(b)
        opts.language = b
    else:
        opts.language = None

    style_b = norm_style.encode("utf-8")
    keepalive.append(style_b)
    opts.style = style_b

    if channel is not None:
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise InvalidInputError(
                f"channel must be a non-negative int or None, got {type(channel).__name__}"
            )
        if channel < 0:
            raise InvalidInputError(f"channel must be >= 0 when specified, got {channel}")

    if max_new_tokens is not None:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise InvalidInputError(
                f"max_new_tokens must be a positive int or None, got {type(max_new_tokens).__name__}"
            )
        if max_new_tokens < 1:
            raise InvalidInputError(
                f"max_new_tokens must be >= 1 when specified, got {max_new_tokens}"
            )

    opts.timestamps = 1 if timestamps else 0
    opts.channel = -1 if channel is None else channel
    opts.max_new_tokens = 0 if max_new_tokens is None else max_new_tokens
    return opts, keepalive


def _convert_result(lib: ctypes.CDLL, raw: PctResult) -> TranscriptionResult:
    try:
        text = raw.text.decode("utf-8", errors="replace") if raw.text else ""
        lang_str = raw.language.decode("utf-8", errors="replace") if raw.language else ""
        lang = lang_str if lang_str else None
        finish = raw.finish_reason.decode("utf-8", errors="replace") if raw.finish_reason else "stop"
        words: list[WordTimestamp] = []
        if raw.words and raw.num_words > 0:
            for i in range(raw.num_words):
                w = raw.words[i]
                words.append(
                    WordTimestamp(
                        word=w.word.decode("utf-8", errors="replace") if w.word else "",
                        start_s=float(w.start_s),
                        end_s=float(w.end_s),
                    )
                )
        return TranscriptionResult(
            text=text,
            language=lang,
            duration_s=float(raw.duration_s),
            finish_reason=finish,
            words=words,
            bucket_s=int(raw.bucket_s),
            encoder_ms=float(raw.encoder_ms),
            decoder_ms=float(raw.decoder_ms),
            decoder_steps=int(raw.decoder_steps),
        )
    finally:
        lib.pct_result_free(ctypes.byref(raw))


_SENTINEL = object()


class TranscriptionStream:
    """Streaming transcription iterator returned by `ASRModel.transcribe_stream`."""

    def __init__(
        self,
        model: "ASRModel",
        pcm: np.ndarray,
        sr: int,
        nch: int,
        opts: PctOptions,
        keepalive: list[bytes],
    ) -> None:
        self._model = model
        self._pcm = pcm
        self._sr = sr
        self._nch = nch
        self._opts = opts
        self._keepalive = keepalive
        self._queue: queue.Queue[Any] = queue.Queue()
        self._cancel_event = threading.Event()
        self._result: Optional[TranscriptionResult] = None
        self._error: Optional[BaseException] = None
        self._done = threading.Event()

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        lib = self._model._lib

        @PCT_STREAM_CB
        def _cb(delta_c: bytes, lang_c: bytes, _ud: Any) -> int:
            if self._cancel_event.is_set():
                return 1
            delta = delta_c.decode("utf-8", errors="replace") if delta_c else ""
            lang = lang_c.decode("utf-8", errors="replace") if lang_c else None
            if lang == "":
                lang = None
            self._queue.put(TranscriptionChunk(delta=delta, language=lang))
            return 1 if self._cancel_event.is_set() else 0

        raw_res = PctResult()
        raw_err = PctError()
        try:
            with self._model._lock:
                if not self._model._handle:
                    raise PandoraASRError("ASRModel has been closed.")
                pcm_ptr = self._pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                status = lib.pct_transcribe_stream(
                    self._model._handle,
                    pcm_ptr,
                    int(self._pcm.shape[0]),
                    self._sr,
                    self._nch,
                    ctypes.byref(self._opts),
                    _cb,
                    None,
                    ctypes.byref(raw_res),
                    ctypes.byref(raw_err),
                )
            if status == PCT_OK:
                self._result = _convert_result(lib, raw_res)
            else:
                lib.pct_result_free(ctypes.byref(raw_res))
                try:
                    raise_for_status(lib, status, raw_err)
                except BaseException as exc:
                    self._error = exc
        except BaseException as exc:
            self._error = exc
        finally:
            self._done.set()
            self._queue.put(_SENTINEL)

    def cancel(self) -> None:
        """Request cooperative cancellation of the ongoing stream."""
        self._cancel_event.set()

    @property
    def result(self) -> TranscriptionResult:
        """Final `TranscriptionResult` (waits for stream completion if needed)."""
        self._done.wait()
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result

    def __iter__(self) -> Iterator[TranscriptionChunk]:
        while True:
            item = self._queue.get()
            if item is _SENTINEL:
                break
            yield item
        self._done.wait()
        if self._error is not None and not (
            isinstance(self._error, CancelledError) and self._cancel_event.is_set()
        ):
            raise self._error

    def __enter__(self) -> "TranscriptionStream":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._done.is_set():
            self.cancel()
            self._done.wait(timeout=5.0)


class ASRModel:
    """Pandora Cohere-Transcribe-2.0-Nano ASR model on Qualcomm QNN HTP."""

    def __init__(self, model_dir: Path, handle: ctypes.c_void_p, runtime: Any = None) -> None:
        self._lib = get_lib()
        self._model_dir = model_dir
        self._handle: Optional[ctypes.c_void_p] = handle
        self._runtime = runtime
        self._lock = threading.Lock()

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Optional[str | os.PathLike[str]] = None,
        *,
        runtime: Optional[Runtime] = None,
    ) -> "ASRModel":
        """Load Cohere-Transcribe-2.0-Nano from a model directory containing `models.json`."""
        if runtime is not None and not isinstance(runtime, Runtime):
            raise TypeError(f"runtime must be a Runtime instance or None, got {type(runtime).__name__}")
        resolved = discover_model_dir(model_dir)
        lib = get_lib()

        out_handle = ctypes.c_void_p()
        err = PctError()
        if runtime is not None:
            with runtime.borrow_handle() as rt_ptr:
                status = lib.pct_create(
                    str(resolved).encode("utf-8"),
                    rt_ptr,
                    ctypes.byref(out_handle),
                    ctypes.byref(err),
                )
        else:
            status = lib.pct_create(
                str(resolved).encode("utf-8"),
                None,
                ctypes.byref(out_handle),
                ctypes.byref(err),
            )
        raise_for_status(lib, status, err)
        return cls(resolved, out_handle, runtime=runtime)

    @property
    def model_dir(self) -> Path:
        return self._model_dir

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return SUPPORTED_LANGUAGES

    @property
    def max_audio_seconds(self) -> float:
        return PCT_MAX_AUDIO_SECONDS

    def transcribe(
        self,
        audio: AudioInput,
        *,
        sample_rate: Optional[int] = None,
        language: Optional[str] = None,
        style: str = "verbatim",
        timestamps: bool = True,
        channel: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        prompt: Optional[str] = None,
        hotwords: Optional[Sequence[str]] = None,
    ) -> TranscriptionResult:
        """Transcribe a single audio clip (up to 35.0 seconds)."""
        pcm, sr, nch = _decode_audio(audio, sample_rate=sample_rate)
        opts, keepalive = _build_options(
            self._lib,
            language=language,
            style=style,
            timestamps=timestamps,
            channel=channel,
            max_new_tokens=max_new_tokens,
            prompt=prompt,
            hotwords=hotwords,
        )
        _ = keepalive

        raw_res = PctResult()
        raw_err = PctError()
        with self._lock:
            if not self._handle:
                raise PandoraASRError("ASRModel has been closed.")
            pcm_ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            status = self._lib.pct_transcribe(
                self._handle,
                pcm_ptr,
                int(pcm.shape[0]),
                sr,
                nch,
                ctypes.byref(opts),
                ctypes.byref(raw_res),
                ctypes.byref(raw_err),
            )
        raise_for_status(self._lib, status, raw_err)
        return _convert_result(self._lib, raw_res)

    def transcribe_batch(
        self,
        audios: Sequence[AudioInput],
        *,
        sample_rates: Optional[Sequence[Optional[int]]] = None,
        language: Optional[str] = None,
        style: str = "verbatim",
        timestamps: bool = True,
        channel: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        prompt: Optional[str] = None,
        hotwords: Optional[Sequence[str]] = None,
    ) -> list[TranscriptionResult]:
        """Transcribe a batch of 1 to 8 audio clips (each up to 35.0 seconds)."""
        if not audios:
            raise InvalidInputError("audios must contain between 1 and 8 clips (got 0).")
        if len(audios) > PCT_MAX_BATCH_SIZE:
            raise InvalidInputError(
                f"Batch size {len(audios)} exceeds maximum {PCT_MAX_BATCH_SIZE}."
            )
        if sample_rates is not None and len(sample_rates) != len(audios):
            raise InvalidInputError("sample_rates length must match audios length.")

        opts, keepalive = _build_options(
            self._lib,
            language=language,
            style=style,
            timestamps=timestamps,
            channel=channel,
            max_new_tokens=max_new_tokens,
            prompt=prompt,
            hotwords=hotwords,
        )
        _ = keepalive

        decoded: list[tuple[np.ndarray, int, int]] = []
        for idx, item in enumerate(audios):
            sr_i = sample_rates[idx] if sample_rates is not None else None
            decoded.append(_decode_audio(item, sample_rate=sr_i))

        n = len(decoded)
        c_inputs = (PctAudioInput * n)()
        for idx, (pcm, sr, nch) in enumerate(decoded):
            c_inputs[idx].pcm = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            c_inputs[idx].num_frames = int(pcm.shape[0])
            c_inputs[idx].sample_rate = sr
            c_inputs[idx].num_channels = nch

        c_results = (PctResult * n)()
        raw_err = PctError()
        with self._lock:
            if not self._handle:
                raise PandoraASRError("ASRModel has been closed.")
            status = self._lib.pct_transcribe_batch(
                self._handle,
                c_inputs,
                n,
                ctypes.byref(opts),
                c_results,
                ctypes.byref(raw_err),
            )
        if status != PCT_OK:
            for idx in range(n):
                self._lib.pct_result_free(ctypes.byref(c_results[idx]))
            raise_for_status(self._lib, status, raw_err)

        return [_convert_result(self._lib, c_results[idx]) for idx in range(n)]

    def transcribe_stream(
        self,
        audio: AudioInput,
        *,
        sample_rate: Optional[int] = None,
        language: Optional[str] = None,
        style: str = "verbatim",
        timestamps: bool = True,
        channel: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        prompt: Optional[str] = None,
        hotwords: Optional[Sequence[str]] = None,
    ) -> TranscriptionStream:
        """Transcribe a single clip and stream decoded text chunks incrementally."""
        with self._lock:
            if not self._handle:
                raise PandoraASRError("ASRModel has been closed.")
        pcm, sr, nch = _decode_audio(audio, sample_rate=sample_rate)
        opts, keepalive = _build_options(
            self._lib,
            language=language,
            style=style,
            timestamps=timestamps,
            channel=channel,
            max_new_tokens=max_new_tokens,
            prompt=prompt,
            hotwords=hotwords,
        )
        return TranscriptionStream(self, pcm, sr, nch, opts, keepalive)

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.pct_destroy(self._handle)
                self._handle = None

    def __enter__(self) -> "ASRModel":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
