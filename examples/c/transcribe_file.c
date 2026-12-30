/* SPDX-License-Identifier: Apache-2.0 */
#include "pandora_cohere_transcribe.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int load_wav_pcm(const char* path, float** out_pcm, size_t* out_frames,
                        uint32_t* out_sr, uint32_t* out_ch) {
  FILE* f = fopen(path, "rb");
  if (!f) return 0;

  unsigned char hdr[12];
  if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) != 0 ||
      memcmp(hdr + 8, "WAVE", 4) != 0) {
    fclose(f);
    return 0;
  }

  uint16_t audio_fmt = 1, bits = 16, channels = 1;
  uint32_t sr = 16000;
  unsigned char chdr[8];
  while (fread(chdr, 1, 8, f) == 8) {
    uint32_t sz = (uint32_t)chdr[4] | ((uint32_t)chdr[5] << 8) |
                  ((uint32_t)chdr[6] << 16) | ((uint32_t)chdr[7] << 24);
    if (memcmp(chdr, "fmt ", 4) == 0 && sz >= 16) {
      unsigned char fmt[16];
      if (fread(fmt, 1, 16, f) != 16) break;
      if (sz > 16 && fseek(f, (long)(sz - 16), SEEK_CUR) != 0) break;
      audio_fmt = (uint16_t)(fmt[0] | (fmt[1] << 8));
      channels = (uint16_t)(fmt[2] | (fmt[3] << 8));
      sr = (uint32_t)fmt[4] | ((uint32_t)fmt[5] << 8) |
           ((uint32_t)fmt[6] << 16) | ((uint32_t)fmt[7] << 24);
      bits = (uint16_t)(fmt[14] | (fmt[15] << 8));
    } else if (memcmp(chdr, "data", 4) == 0 && audio_fmt == 1 && bits == 16 &&
               channels > 0 && sz >= 2) {
      size_t samples = sz / 2;
      int16_t* raw = (int16_t*)malloc(samples * sizeof(int16_t));
      float* pcm = (float*)malloc(samples * sizeof(float));
      if (!raw || !pcm || fread(raw, sizeof(int16_t), samples, f) != samples) {
        free(raw);
        free(pcm);
        fclose(f);
        return 0;
      }
      for (size_t i = 0; i < samples; ++i) {
        pcm[i] = (float)raw[i] / 32768.0f;
      }
      free(raw);
      fclose(f);
      *out_pcm = pcm;
      *out_frames = samples / channels;
      *out_sr = sr;
      *out_ch = channels;
      return 1;
    } else {
      if (fseek(f, (long)sz, SEEK_CUR) != 0) break;
    }
  }
  fclose(f);
  return 0;
}

int main(int argc, char** argv) {
  const char* model_file = (argc >= 2) ? argv[1] : "models/targets/pnpu/cohere-transcribe-2.0-nano-Q8_0.pnpu";
  const char* mmproj_file = (argc >= 3) ? argv[2] : "models/targets/pnpu/mmproj-cohere-transcribe-2.0-nano-Q8_0.pnpu";
  const char* wav_path = (argc >= 4) ? argv[3] : "examples/assets/sample_en.wav";

  float* pcm = NULL;
  size_t frames = 0;
  uint32_t sr = 0, ch = 0;
  if (!load_wav_pcm(wav_path, &pcm, &frames, &sr, &ch)) {
    fprintf(stderr, "Failed to read 16-bit PCM WAV: %s\n", wav_path);
    return 1;
  }

  pct_model_t* model = NULL;
  pct_error_t err = {PCT_OK, NULL};
  if (pct_create(model_file, mmproj_file, NULL, &model, &err) != PCT_OK) {
    fprintf(stderr, "pct_create failed: %s\n", err.message ? err.message : "unknown");
    pct_error_free(&err);
    free(pcm);
    return 1;
  }

  pct_options_t opts = pct_default_options();
  pct_result_t res;
  memset(&res, 0, sizeof(res));
  pct_status_t st = pct_transcribe(model, pcm, frames, sr, ch, &opts, &res, &err);
  free(pcm);
  if (st != PCT_OK) {
    fprintf(stderr, "pct_transcribe failed: %s\n", err.message ? err.message : "unknown");
    pct_error_free(&err);
    pct_destroy(model);
    return 1;
  }

  printf("Language: %s\n", (res.language && res.language[0]) ? res.language : "auto");
  printf("Finish: %s\n", res.finish_reason ? res.finish_reason : "");
  printf("Text: %s\n", res.text ? res.text : "");

  pct_result_free(&res);
  pct_destroy(model);
  return 0;
}
