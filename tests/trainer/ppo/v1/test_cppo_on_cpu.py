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

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.v1.cppo import select_session_rows
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.trainer.utils.config import validate_config
from verl.workers.config.actor import CPPOConfig


def test_largest_keeps_all_turns_of_interleaved_sessions():
    keys = ["a_0_0", "b_0_0", "a_1_2", "b_1_0", "a_1_0"]
    scores = torch.tensor([0.1, 0.8, -0.9, 0.2, 0.0])
    config = CPPOConfig(enabled=True)
    assert select_session_rows(keys, scores, config) == [1, 2, 4]


def test_singleton_and_ties_at_high_pruning():
    keys = ["a_0_0", "b_0_0", "b_1_0", "b_2_0"]
    config = CPPOConfig(enabled=True, pruning_rate=0.99)
    assert select_session_rows(keys, torch.zeros(4), config) == [0, 1]


def test_decimal_pruning_boundary():
    keys = [f"a_{i}_0" for i in range(10)]
    config = CPPOConfig(enabled=True, pruning_rate=0.8)
    assert select_session_rows(keys, torch.arange(10), config) == [8, 9]


@pytest.mark.parametrize("keys, scores", [(["bad"], [1.0]), (["a_0_0"], [float("nan")]), (["a_0_0"], [])])
def test_bad_trajectory_data(keys, scores):
    with pytest.raises(ValueError):
        select_session_rows(keys, torch.tensor(scores), CPPOConfig(enabled=True))


@pytest.mark.parametrize("rate", [-0.1, 1.0])
def test_invalid_pruning_rate(rate):
    with pytest.raises(ValueError):
        CPPOConfig(pruning_rate=rate)


def _config(**kwargs):
    return OmegaConf.create(
        {
            "algorithm": {"adv_estimator": "grpo"},
            "actor_rollout_ref": {"actor": {"strategy": "megatron", "cppo": kwargs, "use_dynamic_bsz": True}},
            "trainer": {"v1": {"trainer_mode": "sync"}, "n_gpus_per_node": 1, "nnodes": 1},
        }
    )


@pytest.mark.parametrize("mode, estimator", [("separate_async", "grpo"), ("sync", "gae")])
def test_incompatible_modes(mode, estimator):
    config = _config(enabled=True)
    config.trainer.v1.trainer_mode = mode
    config.algorithm.adv_estimator = estimator
    with pytest.raises(ValueError, match="CPPO requires"):
        validate_config(config, use_reference_policy=False, use_critic=False)


@pytest.mark.parametrize("enabled, rate", [(False, 0.5), (True, 0.0)])
def test_noop_preserves_actor_path(enabled, rate):
    assert not CPPOConfig().enabled
    trainer = object.__new__(PPOTrainerSync)
    trainer.config = _config(enabled=enabled, pruning_rate=rate)
    batch = KVBatchMeta(keys=["a_0_0"], tags=[{}])
    with (
        patch.object(PPOTrainer, "_update_actor", return_value=batch) as update,
        patch("verl.trainer.ppo.v1.cppo.tq.kv_batch_get") as get,
    ):
        assert trainer._update_actor(batch, {}) is batch
        update.assert_called_once_with(batch, {})
        get.assert_not_called()


def test_only_actor_receives_pruned_batch():
    trainer = object.__new__(PPOTrainerSync)
    trainer.config = _config(enabled=True, pruning_rate=0.5)
    trainer.global_steps = 1
    batch = KVBatchMeta(
        keys=["a_0_0", "a_1_0"],
        tags=[{"seq_len": 1}, {"seq_len": 2}],
        partition_id="train",
        fields=["advantages"],
        extra_info={"temperature": 0.8},
    )
    data = TensorDict(
        {
            "advantages": torch.nested.nested_tensor(
                [torch.tensor([0.1]), torch.tensor([4.0, -0.8])], layout=torch.jagged
            ),
            "response_mask": torch.nested.nested_tensor([torch.tensor([1]), torch.tensor([0, 1])], layout=torch.jagged),
        },
        batch_size=[2],
    )
    metrics = {}
    with (
        patch.object(PPOTrainer, "_update_actor") as update,
        patch("verl.trainer.ppo.v1.cppo.tq.kv_batch_get", return_value=data),
    ):
        result = trainer._update_actor(batch, metrics)
    assert result is batch
    assert result.keys == ["a_0_0", "a_1_0"]
    view = update.call_args.args[0]
    assert view.keys == ["a_1_0"]
    assert view.tags == [batch.tags[1]]
    assert view.fields == batch.fields and view.extra_info == batch.extra_info
    assert view.partition_id == batch.partition_id
    assert metrics["cppo/retained_trajectory_fraction"] == 0.5


@pytest.mark.parametrize("engine", ["dp", "torchtitan", "veomni", "megatron"])
def test_only_megatron_actor_exposes_cppo(engine):
    config_dir = Path(__file__).resolve().parents[4] / "verl/trainer/config"
    overrides = [f"model_engine={engine}", "algorithm.adv_estimator=grpo"]
    if engine == "megatron":
        overrides.extend(
            [
                "actor_rollout_ref.actor.megatron.hidu_config.is_hidu_enabled=true",
                "actor_rollout_ref.actor.cppo.enabled=true",
            ]
        )
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=overrides)
    actor = config.actor_rollout_ref.actor
    assert "cppo" not in config.algorithm
    assert "cppo" not in config.actor_rollout_ref.ref
    if engine == "megatron":
        assert actor.megatron.hidu_config.is_hidu_enabled
        assert instantiate(actor.cppo) == CPPOConfig(enabled=True)
    else:
        assert "cppo" not in actor


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2", "torchtitan", "veomni"])
def test_explicit_cppo_on_other_actors_is_rejected(strategy):
    config = _config(enabled=True)
    config.actor_rollout_ref.actor.strategy = strategy
    with pytest.raises(ValueError, match="Megatron actor"):
        validate_config(config, use_reference_policy=False, use_critic=False)
