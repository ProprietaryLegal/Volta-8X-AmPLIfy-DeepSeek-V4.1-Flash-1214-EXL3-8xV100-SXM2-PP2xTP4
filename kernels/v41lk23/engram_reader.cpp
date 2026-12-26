// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// C interface of QuickEngramReader for ctypes. No CUDA, no Python, no torch:
//   g++ -std=c++17 -O2 -fPIC -shared -pthread engram_reader.cpp \
//       -o v41lk23_engram.so
// and with -DV41_ENGRAM_IDLE_NS=200000 -o v41bt23_engram.so for the chunks' own reader.
#include "engram_reader.h"

using v41lk23::EngramTable;
using v41lk23::QuickEngramReader;

static void say(const std::string& text, char* out, uint64_t size) {
  if (!size) return;
  const size_t n = std::min<size_t>(text.size(), size - 1);
  std::memcpy(out, text.data(), n);
  out[n] = 0;
}

extern "C" {
void* v41lk23_engram_open(uint64_t data, uint64_t bytes, uint64_t control,
                          uint64_t maximum, uint64_t row_bytes, const int* fds,
                          const uint64_t* offsets, const uint64_t* rows,
                          uint64_t timeout_ns, uint64_t helpers, char* error,
                          uint64_t error_size) {
  try {
    return new QuickEngramReader(
        reinterpret_cast<uint8_t*>(data), bytes,
        reinterpret_cast<uint64_t*>(control), maximum, row_bytes,
        {{fds[0], offsets[0], rows[0]}, {fds[1], offsets[1], rows[1]}},
        timeout_ns, helpers);
  } catch (const std::exception& e) {
    say(e.what(), error, error_size);
    return nullptr;
  }
}
void v41lk23_engram_stop(void* reader) {
  static_cast<QuickEngramReader*>(reader)->stop();
}
void v41lk23_engram_error(void* reader, char* error, uint64_t error_size) {
  say(static_cast<QuickEngramReader*>(reader)->error(), error, error_size);
}
void v41lk23_engram_counts(void* reader, uint64_t* out) {
  const auto counts = static_cast<QuickEngramReader*>(reader)->counts();
  std::copy(counts.begin(), counts.end(), out);
}
void v41lk23_engram_go_on(void* reader) {
  static_cast<QuickEngramReader*>(reader)->go_on();
}
uint64_t v41lk23_engram_differed(void* reader, uint64_t* out, uint64_t words) {
  return static_cast<QuickEngramReader*>(reader)->differed(out, words);
}
// 0, or -1 and why the tables cannot be mapped.
int v41lk23_engram_map(void* reader, char* error, uint64_t error_size) {
  try {
    static_cast<QuickEngramReader*>(reader)->map_tables();
    return 0;
  } catch (const std::exception& e) {
    say(e.what(), error, error_size);
    return -1;
  }
}
int v41lk23_engram_mapping(void* reader) {
  return static_cast<QuickEngramReader*>(reader)->mapping();
}
void v41lk23_engram_close(void* reader) {
  delete static_cast<QuickEngramReader*>(reader);
}
}
