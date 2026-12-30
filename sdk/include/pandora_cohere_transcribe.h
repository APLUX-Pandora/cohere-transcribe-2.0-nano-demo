/* SPDX-License-Identifier: Apache-2.0 */
#ifndef PANDORA_COHERE_TRANSCRIBE_H
#define PANDORA_COHERE_TRANSCRIBE_H

#include <stddef.h>
#include <stdint.h>

#include "pandora_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PCT_API __attribute__((visibility("default")))
#else
#define PCT_API
#endif

#define PCT_VERSION "2.0.0"
#define PCT_MAX_BATCH_SIZE 8
#define PCT_MAX_AUDIO_SECONDS 35.0

typedef struct pct_model pct_model_t;

typedef enum pct_status {
  PCT_OK = 0,
  PCT_ERR_INVALID_ARG = 1,
  PCT_ERR_UNSUPPORTED = 2,
  PCT_ERR_AUDIO_TOO_LONG = 3,
  PCT_ERR_MODEL_LOAD = 4,
  PCT_ERR_BACKEND = 5,
  PCT_ERR_CANCELLED = 6,
  PCT_ERR_INTERNAL = 7,
} pct_status_t;

typedef struct pct_error {
  pct_status_t code;
  char* message;
} pct_error_t;

typedef struct pct_audio_input {
  const float* pcm;
  size_t num_frames;
  uint32_t sample_rate;
  uint32_t num_channels;
} pct_audio_input_t;

typedef struct pct_options {
  const char* language;    /* NULL = auto-detect, or 14 official names / ISO codes */
  const char* style;       /* NULL or "verbatim" (default) or "clean" */
  int32_t channel;         /* -1 = downmix to mono (default), >=0 = select channel */
  uint32_t max_new_tokens; /* 0 = default (448) */
} pct_options_t;

typedef struct pct_result {
  char* text;
  char* language;
  double duration_s;
  char* finish_reason;
  double encoder_ms;
  double decoder_ms;
  uint32_t decoder_steps;
} pct_result_t;

/* Return non-zero from callback to cancel decoding. */
typedef int (*pct_stream_cb_t)(const char* delta,
                               const char* language,
                               void* user_data);

PCT_API const char* pct_version(void);
PCT_API pct_options_t pct_default_options(void);
PCT_API pct_status_t pct_create(const char* model_file,
                                const char* mmproj_file,
                                pandora_runtime_t* runtime,
                                pct_model_t** out_model,
                                pct_error_t* out_err);
PCT_API pct_status_t pct_create_ex(const char* model_file,
                                   const char* mmproj_file,
                                   const char* options_json,
                                   pandora_runtime_t* runtime,
                                   pct_model_t** out_model,
                                   pct_error_t* out_err);
PCT_API void pct_destroy(pct_model_t* model);
PCT_API pct_status_t pct_transcribe(pct_model_t* model,
                                    const float* pcm,
                                    size_t num_frames,
                                    uint32_t sample_rate,
                                    uint32_t num_channels,
                                    const pct_options_t* opts,
                                    pct_result_t* out_result,
                                    pct_error_t* out_err);
PCT_API pct_status_t pct_transcribe_batch(pct_model_t* model,
                                          const pct_audio_input_t* inputs,
                                          size_t num_inputs,
                                          const pct_options_t* opts,
                                          pct_result_t* out_results,
                                          pct_error_t* out_err);
PCT_API pct_status_t pct_transcribe_stream(pct_model_t* model,
                                           const float* pcm,
                                           size_t num_frames,
                                           uint32_t sample_rate,
                                           uint32_t num_channels,
                                           const pct_options_t* opts,
                                           pct_stream_cb_t cb,
                                           void* user_data,
                                           pct_result_t* out_result,
                                           pct_error_t* out_err);
PCT_API const char* const* pct_supported_languages(size_t* out_count);
PCT_API void pct_result_free(pct_result_t* result);
PCT_API void pct_error_free(pct_error_t* err);

#ifdef __cplusplus
}
#endif

#endif /* PANDORA_COHERE_TRANSCRIBE_H */
