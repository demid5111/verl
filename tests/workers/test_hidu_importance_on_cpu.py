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

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from verl.hidu.importance.calculate_importance_blocks import AngularDistanceWeightImportanceCalculator
from verl.hidu.importance.select_important_blocks import WeightImportanceAnalysis


def record(calculator, layer, output):
    module = SimpleNamespace(layer_number=layer, training=True)
    inputs = torch.tensor([[[1.0, 0.0]]])
    calculator.forward_hook(module, (), {"hidden_states": inputs}, (torch.tensor([[output]]),))


def test_distance_history(monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    calculator = AngularDistanceWeightImportanceCalculator()
    calculator.enable_calculation()
    record(calculator, 2, [1.0, 0.0])
    record(calculator, 2, [-1.0, 0.0])
    assert calculator.get_importance()[1][2] == pytest.approx(0.5)
    calculator.reset_analyzed_blocks([2])
    assert calculator.get_importance() == {1: {}}


def test_progressive_selection(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "all_gather_object", lambda results, scores: results.__setitem__(0, scores))
    analyzer = WeightImportanceAnalysis(dict(num_hidden_layers=2, selection_ratio=0.5, weight_importance_iterations=1))
    calculator = analyzer.calculator_importance_score
    calculator.enable_calculation()
    record(calculator, 1, [0.0, 1.0])
    record(calculator, 2, [-1.0, 0.0])
    analyzer.selection_step()
    assert analyzer.blocks_to_analyze == [2]
    assert analyzer.blocks_to_freeze == [1]
    record(calculator, 2, [1.0, 0.0])
    assert calculator.get_importance() == {0: {}}
    calculator.enable_calculation()
    record(calculator, 2, [0.0, 1.0])
    analyzer.selection_step()
    assert analyzer.blocks_to_analyze == []
    assert set(analyzer.blocks_to_freeze) == {1, 2}
