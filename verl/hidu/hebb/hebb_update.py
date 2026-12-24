# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Apply Hebbian updates to tensor-parallel Transformer Engine linear layers."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import parallel_state as mpu
from megatron.core.extensions.transformer_engine import (
    TELayerNormColumnParallelLinear,
    TERowParallelLinear,
)


@torch.no_grad()
def all_gather_tp_tensors_hook(module, input, output):
    """Reconstructs the full input, output and weight on each tensor-parallel rank.

    Args:
        module: A TELayerNormColumnParallelLinear or TERowParallelLinear layer.
        input: Positional forward arguments with the activation tensor first.
        output: Forward result, either a tensor or a tuple with the tensor first.

    Returns:
        Detached input and output in sequence-first layout and a weight matrix
        shaped (out_features, in_features). Sequence shards are gathered when
        sequence parallelism is enabled. Unsupported modules return None.
    """
    tp_input = input[0].detach()
    tp_output = output.detach() if isinstance(output, torch.Tensor) else output[0].detach()
    tp_weight = module.weight.detach()
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_size = dist.get_world_size(group=tp_group)
    is_sp = module.sequence_parallel

    if isinstance(module, TELayerNormColumnParallelLinear):
        if is_sp:
            gathered_input = [torch.zeros_like(tp_input) for _ in range(tp_size)]
            dist.all_gather(gathered_input, tp_input, group=tp_group)
            full_input = torch.cat(gathered_input, dim=0)
        else:
            full_input = tp_input.clone()
        gathered_output = [torch.zeros_like(tp_output) for _ in range(tp_size)]
        dist.all_gather(gathered_output, tp_output, group=tp_group)
        full_output = torch.cat(gathered_output, dim=-1)

        gathered_weight = [torch.zeros_like(tp_weight) for _ in range(tp_size)]
        dist.all_gather(gathered_weight, tp_weight, group=tp_group)
        full_weight = torch.cat(gathered_weight, dim=0)

        return full_input, full_output, full_weight
    elif isinstance(module, TERowParallelLinear):
        gathered_input = [torch.zeros_like(tp_input) for _ in range(tp_size)]
        dist.all_gather(gathered_input, tp_input, group=tp_group)
        full_input = torch.cat(gathered_input, dim=-1)

        if is_sp:
            gathered_output = [torch.zeros_like(tp_output) for _ in range(tp_size)]
            dist.all_gather(gathered_output, tp_output, group=tp_group)
            full_output = torch.cat(gathered_output, dim=0)
        else:
            full_output = tp_output.clone()

        gathered_weight = [torch.zeros_like(tp_weight) for _ in range(tp_size)]
        dist.all_gather(gathered_weight, tp_weight, group=tp_group)
        full_weight = torch.cat(gathered_weight, dim=-1)
        return full_input, full_output, full_weight


def hebb_forward_hook(module, input, kwargs, output):
    """Updates the local weight shard in place when module.hebb_update is enabled.

    All tensor-parallel ranks must enter the hook together. The hook computes
    a correlation from batch-averaged activations, subtracts a weight term
    scaled by mean squared output, and normalizes each update column. It
    applies a step of 1e-6 and disables gradients for the updated weight.

    Register with with_kwargs=True. The forward output is left unchanged.

    Args:
        module: Tensor-parallel linear layer with an optional hebb_update flag.
        input: Positional forward arguments containing the input tensor first.
        kwargs: Unused keyword arguments from the forward pass.
        output: Output tensor or tuple containing the tensor first.
    """
    if hasattr(module, "hebb_update") and module.hebb_update:
        full_input, full_output, full_weight = all_gather_tp_tensors_hook(module, input, output)
        lr = 1e-6
        _sequence_axis = 0
        x = torch.permute(full_input, (1, 0, 2))
        y = torch.permute(full_output, (1, 0, 2))
        yx = y.mean(_sequence_axis).transpose(0, 1) @ x.mean(_sequence_axis)
        yw = (y**2).mean(1).mean(0).unsqueeze(1) * full_weight
        delta = F.normalize(yx - yw, dim=0)
        new_weight = lr * delta + full_weight
        new_weight.requires_grad = False
        tp_size = mpu.get_tensor_model_parallel_world_size()
        current_rank = mpu.get_tensor_model_parallel_rank()

        if isinstance(module, TELayerNormColumnParallelLinear):
            start_col = int(current_rank * new_weight.size(0) / tp_size)
            end_col = int(start_col + new_weight.size(0) / tp_size)
            module.weight.data.copy_(new_weight[start_col:end_col, :]).contiguous()
            module.weight.requires_grad_(False)
        elif isinstance(module, TERowParallelLinear):
            start_row = int(current_rank * new_weight.size(1) / tp_size)
            end_row = int(start_row + new_weight.size(1) / tp_size)
            module.weight.data.copy_(new_weight[:, start_row:end_row]).contiguous()
            module.weight.requires_grad_(False)
