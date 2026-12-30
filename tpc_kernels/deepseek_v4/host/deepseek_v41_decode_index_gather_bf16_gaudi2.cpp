// SPDX-License-Identifier: Apache-2.0
#include "deepseek_v41_decode_index_gather_bf16_gaudi2.hpp"
#include <cstring>
extern unsigned char _binary___deepseek_v41_decode_index_gather_bf16_gaudi2_o_start;
extern unsigned char _binary___deepseek_v41_decode_index_gather_bf16_gaudi2_o_end;
using namespace tpc_lib_api;
GlueCodeReturn DeepseekV41DecodeIndexGatherBF16Gaudi2::GetGcDefinitions(
    HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (!p || !out) return GLUE_FAILED;
    if (p->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (p->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!p->nodeParams.nodeParams || p->nodeParams.nodeParamsSize != 2 * sizeof(int))
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const auto* params = static_cast<const int*>(p->nodeParams.nodeParams);
    const int width = params[0], spb = params[1];
    if (width < 128 || width > 9216 || width % 128 || (spb != 64 && spb != 128) ||
        width % spb)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const auto& cache = p->inputTensors[0].geometry;
    const auto& blocks = p->inputTensors[1].geometry;
    const auto& requests = p->inputTensors[2].geometry;
    const auto& output = p->outputTensors[0].geometry;
    if (cache.dims != 2 || cache.dataType != DATA_I32 || cache.maxSizes[0] != 64 ||
        cache.maxSizes[1] < 1)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (blocks.dims != 2 || blocks.dataType != DATA_I32 || blocks.maxSizes[0] < 1 ||
        blocks.maxSizes[1] < 1 || requests.dims != 1 || requests.dataType != DATA_I32 ||
        requests.maxSizes[0] < 1 || requests.maxSizes[0] > 64)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const unsigned batch = requests.maxSizes[0];
    if (output.dims != 3 || output.dataType != DATA_I32 || output.maxSizes[0] != 64 ||
        output.maxSizes[1] != static_cast<unsigned>(width) || output.maxSizes[2] != batch)
        return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    out->indexSpaceRank = batch == 1 ? 1 : 2;
    out->indexSpaceGeometry[0] = 24;
    if (batch > 1) out->indexSpaceGeometry[1] = batch;
    for (unsigned i = 0; i < p->inputTensorNr; ++i) {
        out->inputTensorAccessPattern[i].allRequired = true;
        out->inputTensorAccessPattern[i].sparseAccess = true;
    }
    out->outputTensorAccessPattern[0].allRequired = true;
    out->kernel.paramsNr = 2;
    std::memcpy(out->kernel.scalarParams, params, 2 * sizeof(int));
    const auto size = &_binary___deepseek_v41_decode_index_gather_bf16_gaudi2_o_end -
                      &_binary___deepseek_v41_decode_index_gather_bf16_gaudi2_o_start;
    const auto capacity = out->kernel.elfSize;
    out->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf,
                &_binary___deepseek_v41_decode_index_gather_bf16_gaudi2_o_start, size);
    return GLUE_SUCCESS;
}
