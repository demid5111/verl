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

"""Locate decoder layers in supported Megatron model wrappers."""

import json
from enum import Enum
from pathlib import Path


class SupportedArchitectures(Enum):
    """Hugging Face model types supported by the HiDU layer lookup."""

    QWEN3 = "qwen3"
    QWEN3_5 = "qwen3_5"


def get_model_architecture_from_path(model_path: Path) -> SupportedArchitectures:
    """Reads the model architecture from a local Hugging Face configuration.

    Args:
        model_path: Directory containing config.json.

    Returns:
        The supported architecture matching the model_type field.

    Raises:
        OSError: If the configuration file cannot be read.
        KeyError: If model_type is missing.
        ValueError: If the JSON is invalid or the model type is unsupported.
    """
    config_file_path = model_path / "config.json"
    with config_file_path.open() as config_file:
        config = json.load(config_file)
    return SupportedArchitectures(config["model_type"])


def get_model_layers(model):
    """Locates the decoder layers in a wrapped Megatron model.

    Args:
        model: Doubly wrapped model whose config.hf_model_id points to a
            local model directory.

    Returns:
        The decoder layers of Qwen3 or the language decoder layers of Qwen3.5.

    Raises:
        ValueError: If the model architecture is unsupported or the JSON is invalid.
    """
    model_type = get_model_architecture_from_path(Path(model.config.hf_model_id))
    if model_type is SupportedArchitectures.QWEN3:
        return model.module.module.decoder.layers
    elif model_type is SupportedArchitectures.QWEN3_5:
        return model.module.module.language_model.decoder.layers
    else:
        raise ValueError("Cannot get model layers")
