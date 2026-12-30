// SPDX-License-Identifier: Apache-2.0
#include "deepseek_v41_decode_topk_emit2_gaudi2.hpp"
#include <cstring>
extern unsigned char _binary___deepseek_v41_decode_topk_emit2_gaudi2_o_start;
extern unsigned char _binary___deepseek_v41_decode_topk_emit2_gaudi2_o_end;
using namespace tpc_lib_api;
GlueCodeReturn DeepseekV41DecodeTopkEmit2Gaudi2::GetGcDefinitions(
    HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (!p || !out) return GLUE_FAILED;
    if (p->inputTensorNr != 4) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (p->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!p->nodeParams.nodeParams || p->nodeParams.nodeParamsSize != 4 * sizeof(int))
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const auto* params = static_cast<const int*>(p->nodeParams.nodeParams);
    const int meta_width = params[0], topk = params[1], spb = params[2];
    const int workers = params[3];
    if (workers < 1 || workers > 24 || meta_width < 1 + 8 + 2 * workers ||
        (meta_width - 1 - 2 * workers) % 2 ||
        (meta_width - 1 - 2 * workers) / 2 > 288 ||
        (spb != 64 && spb != 128) || topk < 1 || topk > 512)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const auto& metadata = p->inputTensors[0].geometry;
    const auto& blocks = p->inputTensors[1].geometry;
    const auto& requests = p->inputTensors[2].geometry;
    const auto& visible = p->inputTensors[3].geometry;
    const auto& output = p->outputTensors[0].geometry;
    if (metadata.dims != 2 || metadata.dataType != DATA_I32 ||
        metadata.maxSizes[0] != static_cast<unsigned>(meta_width) ||
        metadata.maxSizes[1] < 1 || metadata.maxSizes[1] > 64)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const unsigned batch = metadata.maxSizes[1];
    if (blocks.dims != 2 || blocks.dataType != DATA_I32 ||
        blocks.maxSizes[0] < 1 || blocks.maxSizes[1] < 1 ||
        requests.dims != 1 || requests.dataType != DATA_I32 ||
        requests.maxSizes[0] != batch ||
        visible.dims != 1 || visible.dataType != DATA_I32 ||
        visible.maxSizes[0] != batch)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (output.dims != 2 || output.dataType != DATA_I32 ||
        output.maxSizes[0] != static_cast<unsigned>(topk) ||
        output.maxSizes[1] != batch)
        return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = 24;
    out->indexSpaceGeometry[1] = batch;
    for (unsigned i = 0; i < p->inputTensorNr; ++i) {
        out->inputTensorAccessPattern[i].allRequired = true;
        out->inputTensorAccessPattern[i].sparseAccess = true;
    }
    out->outputTensorAccessPattern[0].allRequired = true;
    out->kernel.paramsNr = 4;
    std::memcpy(out->kernel.scalarParams, params, 4 * sizeof(int));
    const auto size = &_binary___deepseek_v41_decode_topk_emit2_gaudi2_o_end -
                      &_binary___deepseek_v41_decode_topk_emit2_gaudi2_o_start;
    const auto capacity = out->kernel.elfSize;
    out->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf,
                &_binary___deepseek_v41_decode_topk_emit2_gaudi2_o_start, size);
    return GLUE_SUCCESS;
}
