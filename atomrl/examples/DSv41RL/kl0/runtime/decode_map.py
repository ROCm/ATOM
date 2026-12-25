# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

KERNELS = {
    (1792, 5120): "flydsl_bmm_mxfp8_mfma_t64x64x128_w2x2_nb3_sk1",
    (8192, 1280): "flydsl_bmm_mxfp8_mfma_t128x64x128_w4x1_nb2_sk1",
    (5120, 2048): "flydsl_bmm_mxfp8_mfma_t128x64x128_w4x1_nb2_sk1",
    (4096, 1280): "flydsl_bmm_mxfp8_mfma_t64x64x128_w2x2_nb3_sk1",
    (1152, 5120): "flydsl_bmm_mxfp8_mfma_t64x64x128_w2x2_nb3_sk1",
    (5120, 576): "flydsl_bmm_mxfp8_mfma_t64x128x128_w2x2_nb3_sk1",
}
