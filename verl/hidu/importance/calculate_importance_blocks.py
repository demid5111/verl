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

"""Measure how much transformer blocks change the direction of hidden states."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class ImportanceCalculationState:
    """Tracks the state of distance collection.

    Attributes:
        enable: Whether the forward hook records distances.
        layers_to_analyze: Layer identifiers supplied at the last reset.
    """

    enable: bool
    layers_to_analyze: list[str]


class AngularDistanceWeightImportanceCalculator:
    """Accumulates angular distances by layer on the current distributed rank."""

    _distance: dict[str, list[float]] = {}

    def __init__(self) -> None:
        """Starts with an empty history and collection disabled."""
        self._distance = {}
        self._state = ImportanceCalculationState(enable=False, layers_to_analyze=[])

    def get_importance(self) -> dict[str, float]:
        """Summarizes the distances recorded on this rank.

        Returns:
            A dictionary mapping the global rank to a dictionary of layer
            numbers and their mean angular distances.
        """
        npu_rank = {}
        distance_dict = {}
        for transformer_block_index, distance in self._distance.items():
            distance_dict[transformer_block_index] = float(np.mean(distance))
        npu_rank[torch.distributed.get_rank()] = distance_dict
        return npu_rank

    def reset_analyzed_blocks(self, transformer_block: list[str]):
        """Clears the distance history and records a layer list.

        Args:
            transformer_block: Layer identifiers to store in the collection state.
        """
        self._state.layers_to_analyze = transformer_block
        current_transformer_blocks = list(self._distance.keys())
        for transformer_block in current_transformer_blocks:
            self._distance.pop(transformer_block, None)

    def forward_hook(self, module, _, kwargs, output) -> None:
        """Records distances for training or Hebbian blocks when collection is enabled.

        Args:
            module: Transformer block with a layer_number attribute.
            _: Unused positional arguments from the forward pass.
            kwargs: Forward arguments containing sequence-first hidden_states.
            output: Forward result whose first element holds sequence-first activations.
        """
        if (module.training or (hasattr(module, "hebb_update")) and module.hebb_update) and self._state.enable:
            input_ = kwargs["hidden_states"].transpose(1, 0)
            output_ = output[0].transpose(1, 0)
            distance = self.compute_block_distance(input_, output_)
            if module.layer_number not in list(self._distance.keys()):
                self._distance[module.layer_number] = [sum(distance) / len(distance)]
            self._distance[module.layer_number].append(sum(distance) / len(distance))

    def enable_calculation(self) -> None:
        """Starts collecting distances without clearing previous observations."""
        self._state.enable = True

    def disable_calculation(self) -> None:
        """Pauses collection and retain the recorded distances."""
        self._state.enable = False

    def angular_distance(self, x_l: torch.Tensor, x_l_plus_n: torch.Tensor) -> torch.Tensor:
        """Computes the mean normalized angle between corresponding token vectors.

        Args:
            x_l: Input activations of shape (sequence_length, hidden_size).
            x_l_plus_n: Output activations with the same shape as x_l.

        Returns:
            The mean angle divided by pi as a float, or None if the first cosine
            similarity is NaN. Later NaNs use the largest valid similarity.
        """
        x_l_norm = x_l / torch.norm(x_l, p=2, dim=-1, keepdim=True)
        x_l_plus_n_norm = x_l_plus_n / torch.norm(x_l_plus_n, dim=-1, keepdim=True)
        cosine_similarity = (x_l_norm * x_l_plus_n_norm).sum(-1)
        if cosine_similarity.isnan()[0].item():
            return None
        good_value = cosine_similarity[~cosine_similarity.isnan()].max()
        cosine_similarity[cosine_similarity.isnan()] = good_value
        distance = torch.acos(cosine_similarity.clamp(min=-1.0, max=1.0)) / torch.pi
        return float(distance.mean().item())

    def get_max(self, distances: list[Optional[float]]) -> list[float]:
        """Fills missing and zero distances with the batch maximum.

        Args:
            distances: Per-sequence distances, possibly containing None.

        Returns:
            A new list with each None or zero replaced by the maximum distance,
            using zero when all entries are missing.
        """
        distances_without_none = list(map(lambda x: 0 if x is None else x, distances))
        return list(map(lambda x: x or max(distances_without_none), distances))
        return max(distances)

    def compute_block_distance(self, hidden_states: list[torch.Tensor], outputs: list[torch.Tensor]) -> list[float]:
        """Computes angular distances for a batch of sequences.

        Args:
            hidden_states: Batch of input sequences with one vector per token.
            outputs: Corresponding output sequences in batch-first order.

        Returns:
            One distance per paired sequence, with missing and zero distances
            replaced by get_max.
        """
        distances = []
        for microbatch_input, microbatch_output in zip(hidden_states, outputs, strict=False):
            blocks_distance = self.angular_distance(microbatch_input, microbatch_output)
            distances.append(blocks_distance)
        return self.get_max(distances)
