// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// exl3_wide.so (VLLM_V41_EXL3_WIDE): exl3_panel.cu with its longest tiles first and, from exl3_wide_rows on, the loop of 64 columns a warp.
#define EXL3_WIDE
#include "exl3_panel.cu"
