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

"""Select transformer blocks using angular distances collected across ranks."""

import numpy as np
import torch
import torch.distributed as dist

from verl.hidu.importance.calculate_importance_blocks import AngularDistanceWeightImportanceCalculator


class WeightImportanceAnalysis:
    """Selects transformer blocks using scores from all distributed ranks.

    Attributes:
        weight_importance_iterations: Training steps between selection rounds.
        blocks_to_freeze: One-based layer numbers excluded from updates.
        blocks_to_analyze: Candidates for the next selection round.
        calculator_importance_score: Collector for this rank's angular distances.
        npu_cards: Number of ranks in the default process group.
    """

    def __init__(self, hidu_config: dict) -> None:
        """Initializes all decoder blocks as candidates after distributed setup.

        Args:
            hidu_config: Mapping with weight_importance_iterations (selection
                interval), selection_ratio (fraction retained per round), and
                num_hidden_layers (initial candidate count).
        """
        self.weight_importance_iterations = hidu_config["weight_importance_iterations"]
        self._selection_ratio = hidu_config["selection_ratio"]
        self._num_hidden_layers = hidu_config["num_hidden_layers"]

        self.blocks_to_freeze: list[int] = []
        self.blocks_to_analyze = [i for i in range(1, self._num_hidden_layers + 1)]
        self.calculator_importance_score = AngularDistanceWeightImportanceCalculator()
        self.npu_cards = torch.distributed.get_world_size()

    def state_dict(self) -> dict:
        """Snapshot the ordered candidates at a completed training step."""
        return {
            "num_hidden_layers": self._num_hidden_layers,
            "blocks_to_analyze": self.blocks_to_analyze.copy(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore the selection without running another selection round."""
        blocks = state["blocks_to_analyze"]
        if state["num_hidden_layers"] != self._num_hidden_layers:
            raise ValueError("HiDU checkpoint has a different number of hidden layers")
        if (
            not isinstance(blocks, list)
            or any(type(i) is not int or not 1 <= i <= self._num_hidden_layers for i in blocks)
            or len(set(blocks)) != len(blocks)
        ):
            raise ValueError("Invalid HiDU checkpoint block selection")
        self.blocks_to_analyze = blocks.copy()
        self._reset_after_selection()

    def provided_forward_hook(self):
        """Provides the hook used to measure block importance.

        Returns:
            A bound forward hook to register with with_kwargs=True.
        """
        return self.calculator_importance_score.forward_hook

    def selection_step(self) -> None:
        """Average scores across reporting ranks and update the frozen layer list.

        All ranks must participate. Each candidate needs a score from at least
        one rank. Only retained blocks enter the next round. After selection,
        clear the distance history and pause collection.

        Raises:
            ZeroDivisionError: If no rank reports a score for a candidate.
        """
        blocks_importance = self.calculator_importance_score.get_importance()
        output = [None for _ in range(self.npu_cards)]
        dist.all_gather_object(output, blocks_importance)
        blocks_importance = {block_number: score for subblocks in output for block_number, score in subblocks.items()}
        importance_common = {}
        for block in self.blocks_to_analyze:
            temp_average_block = 0
            num_card = 0
            for card in list(blocks_importance.keys()):
                if block in list(blocks_importance[card].keys()):
                    num_card += 1
                    temp_average_block += blocks_importance[card][block]
            importance_common[block] = temp_average_block / num_card

        blocks_importance = importance_common
        selection_ratio = self._selection_ratio
        self.blocks_to_analyze = self.get_adapters_to_train(
            layers_importance=blocks_importance,
            selection_ratio=selection_ratio,
        )

        self._reset_after_selection()

    def _reset_after_selection(self) -> None:
        self.blocks_to_freeze = list(set(range(1, self._num_hidden_layers + 1)) - set(self.blocks_to_analyze))

        self.calculator_importance_score.reset_analyzed_blocks(self.blocks_to_freeze)
        self.calculator_importance_score.disable_calculation()

    def get_adapters_to_train(
        self,
        layers_importance: dict[int, float],
        selection_ratio: float,
    ) -> list[int]:
        """Returns block identifiers in descending order of importance.

        Args:
            layers_importance: Mapping from candidate block identifiers to scores.
            selection_ratio: Fraction of the current candidates to retain.

        Returns:
            Block identifiers ranked by decreasing score. The retained count is
            rounded down and may be zero.
        """
        all_blocks = np.array(list(layers_importance.keys()))
        all_importance = np.array(list(layers_importance.values()))
        sorted_indices = all_importance.argsort()[::-1]
        sorted_blocks = all_blocks[sorted_indices]

        return list(sorted_blocks[: int(len(sorted_blocks) * selection_ratio)].tolist())
