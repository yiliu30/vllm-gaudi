// SPDX-License-Identifier: Apache-2.0
#include "deepseek_v41_decode_topk_emit_gaudi2.hpp"
#include <cstring>
extern unsigned char _binary___deepseek_v41_decode_topk_emit_gaudi2_o_start;
extern unsigned char _binary___deepseek_v41_decode_topk_emit_gaudi2_o_end;
using namespace tpc_lib_api;
GlueCodeReturn DeepseekV41DecodeTopkEmitGaudi2::GetGcDefinitions(
    HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (!p || !out) return GLUE_FAILED;
    if (p->inputTensorNr != 4) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (p->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!p->nodeParams.nodeParams || p->nodeParams.nodeParamsSize != 3 * sizeof(int))
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const auto* params = static_cast<const int*>(p->nodeParams.nodeParams);
    const int meta_width = params[0], topk = params[1], spb = params[2];
    if (meta_width < 9 || (meta_width - 1) % 2 || (spb != 64 && spb != 128) ||
        topk < 1 || topk > 512)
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
    out->indexSpaceGeometry[0] = 1;
    out->indexSpaceGeometry[1] = batch;
    auto& metadata_access = out->inputTensorAccessPattern[0];
    metadata_access.mapping[0] = {
        0, 0, 0, static_cast<float>(meta_width - 1)};
    metadata_access.mapping[1] = {1, 1, 0, 0};
    out->inputTensorAccessPattern[1].allRequired = true;
    auto& request_access = out->inputTensorAccessPattern[2];
    request_access.mapping[0] = {1, 1, 0, 0};
    auto& visible_access = out->inputTensorAccessPattern[3];
    visible_access.mapping[0] = {1, 1, 0, 0};
    auto& output_access = out->outputTensorAccessPattern[0];
    output_access.mapping[0] = {
        0, 0, 0, static_cast<float>(topk - 1)};
    output_access.mapping[1] = {1, 1, 0, 0};
    out->kernel.paramsNr = 3;
    std::memcpy(out->kernel.scalarParams, params, 3 * sizeof(int));
    const auto size = &_binary___deepseek_v41_decode_topk_emit_gaudi2_o_end -
                      &_binary___deepseek_v41_decode_topk_emit_gaudi2_o_start;
    const auto capacity = out->kernel.elfSize;
    out->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf,
                &_binary___deepseek_v41_decode_topk_emit_gaudi2_o_start, size);
    return GLUE_SUCCESS;
}
