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

import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from tensordict import TensorDict

from verl.hidu import model_state_manager
from verl.workers import engine_workers
from verl.workers.config.engine import CheckpointConfig
from verl.workers.engine_workers import TrainingWorker


@pytest.fixture
def make_worker(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "all_gather_object", lambda output, scores: output.__setitem__(0, scores))

    class DDP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = Mock()
            self.layer.modules.return_value = []

    monkeypatch.setitem(sys.modules, "megatron.core.distributed", SimpleNamespace(DistributedDataParallel=DDP))
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.extensions.transformer_engine",
        SimpleNamespace(TELayerNormColumnParallelLinear=Mock, TERowParallelLinear=Mock),
    )
    monkeypatch.setitem(sys.modules, "verl.hidu.hebb.hebb_update", SimpleNamespace(hebb_forward_hook=Mock()))
    monkeypatch.setattr(engine_workers, "get_model_layers", lambda model: [model.layer])
    config = dict(
        is_hidu_enabled=True,
        num_hidden_layers=4,
        weight_importance_iterations=2,
        selection_ratio=0.5,
        final_index_for_hebb=2,
    )

    def build():
        worker = TrainingWorker.__new__(TrainingWorker)
        worker._rank = 0
        worker.engine_config = {"hidu_config": config}
        worker.checkpoint_config = CheckpointConfig()
        worker.engine = Mock()
        worker.engine.module = [DDP()]
        return worker

    return build


@pytest.mark.parametrize("fail", [False, True])
def test_hebb_updates_only_during_actor_training(make_worker, monkeypatch, tmp_path, fail):
    # Run the real hook with one local shard and no Megatron installation.
    mpu = Mock()
    mpu.get_tensor_model_parallel_world_size.return_value = 1
    mpu.get_tensor_model_parallel_rank.return_value = 0
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(parallel_state=mpu))
    te = sys.modules["megatron.core.extensions.transformer_engine"]
    te.TELayerNormColumnParallelLinear = torch.nn.Linear
    hook_path = Path(model_state_manager.__file__).parent / "hebb" / "hebb_update.py"
    hook = runpy.run_path(str(hook_path))["hebb_forward_hook"]
    monkeypatch.setattr(sys.modules["verl.hidu.hebb.hebb_update"], "hebb_forward_hook", hook)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(dist, "all_gather", lambda outputs, value, group: outputs[0].copy_(value))
    monkeypatch.setattr(model_state_manager, "get_model_layers", lambda model: [model.layer])

    original = make_worker()
    original.init_hidu(original.engine_config["hidu_config"])
    original.save_checkpoint(str(tmp_path))
    worker = make_worker()
    model = worker.engine.module[0]
    linear = torch.nn.Linear(2, 2, bias=False)
    linear.sequence_parallel = False
    torch.nn.init.eye_(linear.weight)
    model.layer = torch.nn.Sequential(linear)
    model.layer.layer_number = 1
    worker.load_checkpoint(str(tmp_path))
    inputs = torch.ones(1, 1, 2)

    def check_inference():
        before = linear.weight.detach().clone()
        model.eval()
        with torch.no_grad():
            model.layer(inputs)
        assert torch.equal(linear.weight, before)

    check_inference()
    worker.engine.train_mode.return_value = nullcontext()
    worker.engine.is_mp_src_rank_with_outputs.return_value = False
    worker.profiler = Mock()
    worker._make_mini_batches = lambda data: (iter([TensorDict({}, batch_size=[1])]), 1)

    def train(batch):
        assert not linear.training
        model.layer(inputs)
        if fail:
            raise RuntimeError("interrupted training")

    worker.train_batch = train
    with pytest.raises(RuntimeError, match="interrupted training") if fail else nullcontext():
        worker.train_mini_batch(TensorDict({"iteration": 1}, batch_size=[]))
    assert not torch.equal(linear.weight, torch.eye(2))
    assert not model.layer.hebb_update and not linear.hebb_update
    check_inference()

    # A newly frozen block must no longer update on the next training pass.
    before = linear.weight.detach().clone()
    with worker.state_model_manager.hybrid_training_mode([model], [1], [1]):
        model.layer(inputs)
    assert torch.equal(linear.weight, before)


@pytest.mark.parametrize("rounds", [0, 1, 3])
def test_resume_selection(make_worker, tmp_path, rounds):
    original = make_worker()
    original.init_hidu(original.engine_config["hidu_config"])

    def select(analyzer):
        analyzer.calculator_importance_score.get_importance = lambda: {0: {1: 0.3, 2: 0.1, 3: 0.4, 4: 0.2}}
        analyzer.selection_step()

    for _ in range(rounds):
        select(original.weight_analyzer)
    original.save_checkpoint(str(tmp_path))
    resumed = make_worker()
    resumed.load_checkpoint(str(tmp_path))
    resumed.engine.load_checkpoint.assert_called_once()
    resumed.init_hidu(resumed.engine_config["hidu_config"])
    resumed.engine.module[0].layer.register_forward_hook.assert_called_once()
    for _ in range(2):
        assert resumed.weight_analyzer.blocks_to_analyze == original.weight_analyzer.blocks_to_analyze
        assert resumed.weight_analyzer.blocks_to_freeze == original.weight_analyzer.blocks_to_freeze
        select(original.weight_analyzer)
        select(resumed.weight_analyzer)


def test_legacy_checkpoint(make_worker, tmp_path, caplog):
    worker = make_worker()
    worker.load_checkpoint(str(tmp_path))
    worker.engine.load_checkpoint.assert_called_once()
    assert "Previous block selections cannot be restored" in caplog.text


def test_invalid_selection(make_worker):
    worker = make_worker()
    worker.init_hidu(worker.engine_config["hidu_config"])
    with pytest.raises(ValueError, match="Invalid HiDU"):
        worker.weight_analyzer.load_state_dict({"num_hidden_layers": 4, "blocks_to_analyze": [2, 2]})
