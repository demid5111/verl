"""Configure gradient and Hebbian updates for Megatron decoder layers."""

from typing import List
from verl.hidu.utils import get_model_layers


class ModelStateManager:
    """Applies HiDU training modes to the first model chunk."""


    def hybrid_training_mode(
            self, model, blocks_for_freeze: List[int],
            blocks_for_hebb_update: List[int],
    ) -> None:
        """Configures the first model chunk in place before a training pass.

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

        for module in get_model_layers(model[0]):
            if (
                module.layer_number in blocks_for_hebb_update or module.layer_number in blocks_for_freeze
            ):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            for sub_module in module.modules():
                sub_module.hebb_update = (
                    module.layer_number in blocks_for_hebb_update and module.layer_number not in blocks_for_freeze
                )
                sub_module.checkpointing = (
                    module.layer_number not in blocks_for_hebb_update  and module.layer_number not in blocks_for_freeze
                )

    def _freeze_embedding_layer(self, model) -> None:
        """Disables gradients for parameters whose names contain "embedding".

        Args:
            model: Sequence of model chunks. Only the first chunk is modified.
        """
        for name, param in model[0].named_parameters():
            if "embedding" in name:
                param.requires_grad = False
