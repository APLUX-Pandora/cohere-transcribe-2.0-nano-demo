# C ABI

`sdk/include/pandora_cohere_transcribe.h` · `sdk/lib/libpandora_cohere_transcribe.so` · Native C99 interface for on-device Cohere-Transcribe-2.0-Nano ASR on Qualcomm NPU via PNPU (`PNPU v0.13.2`).

## Build and link

Install the bundled Runtime wheel first (`python -m pip install sdk/wheels/pandora_runtime-*.whl`). From the Demo root, compile against the shipped header and library; the host runtime is statically merged into `sdk/lib/libpandora_cohere_transcribe.so` and loads its DSP runtime libraries from `sdk/lib/pnpu/`:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lpandora_cohere_transcribe -Wl,-rpath,'$ORIGIN/sdk/lib' -o your_app
```

## Lifecycle

```text
pct_create / pct_create_ex -> pct_transcribe / pct_transcribe_batch / pct_transcribe_stream -> pct_result_free -> pct_destroy
```

If `pct_create` or `pct_create_ex` fails, `*out_model` remains `NULL`, inspect and free `out_err` via `pct_error_free`, and retry with valid arguments. If any transcribe call fails, free `out_err` via `pct_error_free`; the model handle remains valid for subsequent calls. Always call `pct_result_free` on every populated `pct_result_t` before discarding it, and call `pct_destroy` when finished.

## Functions

| Function | Purpose | Returns |
| --- | --- | --- |
| `pct_version` | Return the SDK version string | `const char*` |
| `pct_default_options` | Return a `pct_options_t` initialized with defaults | `pct_options_t` |
| `pct_create` | Load encrypted `.pnpu` `model_file` and `mmproj_file` with default load options | `pct_status_t` |
| `pct_create_ex` | Load encrypted `.pnpu` files with optional JSON load options (`options_json`) | `pct_status_t` |
| `pct_destroy` | Release model resources (`NULL`-safe) | `void` |
| `pct_transcribe` | Transcribe a single float32 PCM buffer (`<= 35.0` s) | `pct_status_t` |
| `pct_transcribe_batch` | Transcribe 1 to 8 PCM buffers | `pct_status_t` |
| `pct_transcribe_stream` | Transcribe with incremental token callback and cancellation | `pct_status_t` |
| `pct_supported_languages` | Return static array of supported language names | `const char* const*` |
| `pct_result_free` | Free heap memory inside `pct_result_t` | `void` |
| `pct_error_free` | Free heap message inside `pct_error_t` | `void` |

### `pct_create_ex` `options_json`

Pass optional initialization settings as a JSON object:

```json
{
  "async_init": true,
  "load_threads": 3
}
```

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `PCT_OK` (0) | Success | Read `out_result` and free with `pct_result_free` |
| `PCT_ERR_INVALID_ARG` (1) | Invalid argument, pointer, language, style, or batch size | Fix caller inputs |
| `PCT_ERR_UNSUPPORTED` (2) | Requested feature, performance mode, or NPU device is not supported | Remove unsupported option |
| `PCT_ERR_AUDIO_TOO_LONG` (3) | Clip exceeds 35.0 seconds | Split audio into chunks `<= 35.0` s |
| `PCT_ERR_MODEL_LOAD` (4) | Model files missing, plaintext `.gguf` rejected, tampered `.pnpu`, or LMS error | Check model paths and `sudo lms check` |
| `PCT_ERR_BACKEND` (5) | NPU execution error | Inspect error message and retry or recreate model |
| `PCT_ERR_CANCELLED` (6) | Stream callback returned non-zero | Expected after caller-initiated cancellation |
| `PCT_ERR_INTERNAL` (7) | Unexpected internal error | Log error message and free with `pct_error_free` |

## Threads and ownership

- Input PCM buffers and `pct_options_t` strings are borrowed only for the duration of the call.
- `pct_result_t` and `pct_error_t` strings are owned by the caller and must be freed with `pct_result_free` and `pct_error_free`.
- `pct_version()` and `pct_supported_languages()` return static read-only pointers that must not be freed.
- Calls on the same `pct_model_t*` are serialized internally; destroy a model only after all active calls on it have returned.
- If a non-`NULL` `pandora_runtime_t*` is passed to `pct_create` or `pct_create_ex`, the model queries its settings at load time and the caller remains responsible for destroying the runtime handle.

## Example

A complete program is in [examples/c/transcribe_file.c](../examples/c/transcribe_file.c).
