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

"""Configure gradient and Hebbian updates for Megatron decoder layers."""

from collections.abc import Iterator
from contextlib import contextmanager

from verl.hidu.utils import get_model_layers


class ModelStateManager:
    """Applies HiDU training modes to the first model chunk."""

    @contextmanager
    def hybrid_training_mode(
        self,
        model,
        blocks_for_freeze: list[int],
        blocks_for_hebb_update: list[int],
    ) -> Iterator[None]:
        """Enable Hebbian updates only for the duration of a training pass.

        Frozen layers take precedence over Hebbian layers. Both run in evaluation
        mode without parameter gradients. Only the remaining layers receive the
        checkpointing flag. This method does not restore previously disabled gradients.

        Args:
            model: Sequence of wrapped Megatron model chunks.
            blocks_for_freeze: One-based layer numbers excluded from both update modes.
            blocks_for_hebb_update: One-based layer numbers eligible for Hebbian updates.
        """
        model[0].train()
        self._freeze_embedding_layer(model)

        for name, param in model[0].named_parameters():
            if "vision_model" in name:
                param.requires_grad = False

        hebb_modules = []
        try:
            for module in get_model_layers(model[0]):
                frozen = module.layer_number in blocks_for_freeze
                hebbian = not frozen and module.layer_number in blocks_for_hebb_update
                if frozen or hebbian:
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                for sub_module in module.modules():
                    if hebbian:
                        hebb_modules.append(sub_module)
                    sub_module.hebb_update = hebbian
                    sub_module.checkpointing = not frozen and not hebbian
            yield
        finally:
            for sub_module in hebb_modules:
                sub_module.hebb_update = False

    def _freeze_embedding_layer(self, model) -> None:
        """Disables gradients for parameters whose names contain "embedding".

        Args:
            model: Sequence of model chunks. Only the first chunk is modified.
        """
        for name, param in model[0].named_parameters():
            if "embedding" in name:
                param.requires_grad = False
