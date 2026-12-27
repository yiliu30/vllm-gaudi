# SPDX-License-Identifier: Apache-2.0
"""HPU partition for DeepSeek-V4.1-Flash (text-only).

See deepseek_v41_gaudi3_opt/deepseek_v41_hpu.md for the design and milestones.
"""

from vllm_gaudi.models.deepseek_v41.model import HpuDeepseekV41ForCausalLM

__all__ = ["HpuDeepseekV41ForCausalLM"]
