import torch
import transfer_queue as tq

from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.transferqueue_utils import KVBatchMeta

import numpy as np 
from tensordict import TensorDict
from verl.protocol import DataProto

from verl.trainer.ppo import core_algos
from verl.trainer.ppo.trainer_utils import apply_kl_penalty
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
from verl.trainer.distillation import is_distillation_enabled

from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.workers.utils.padding import response_to_nested
from verl.utils.py_functional import rename_dict


class CPPOTrainer(PPOTrainerSync):
    def _apply_cppo(self, batch: KVBatchMeta) -> KVBatchMeta:
        pruning_rate = self.config.algorithm.cppo.pruning_rate
        data = tq.kv_batch_get(
            keys = batch.keys,
            partition_id = batch.partition_id,
            select_fields=["adv_per_compl"]
            )

        retain_rate = 1 - pruning_rate
        advantages = data['adv_per_compl']

        assert advantages.dim() == 1, "advantages must be a one-dimensional tensor"

        num_prompts = self.config.data.train_batch_size
        compl_per_prompt = advantages.shape[0] // num_prompts

        k_per_prompt = int(compl_per_prompt * retain_rate)
        adv_by_prompt = advantages.reshape(num_prompts, -1)
        scores_by_prompt = adv_by_prompt.abs()


        if self.config.algorithm.cppo.metric in ["largest", "smallest"]:
            largest_flag = (
                self.config.algorithm.cppo.metric == "largest"
            )

            local_indices = torch.topk(
                scores_by_prompt,
                k=k_per_prompt,
                dim = 1,
                largest = largest_flag,
                sorted = False).indices

            local_indices = local_indices.sort(dim=1).values

            prompt_offsets = (
                torch.arange(num_prompts, device = local_indices.device, dtype = local_indices.dtype)[:, None] * compl_per_prompt
            )

            indices = (local_indices + prompt_offsets).reshape(-1)
        else:
            raise NotImplementedError

        indices = torch.sort(indices)[0]
        selected_keys = [
            batch.keys[i] for i in indices.tolist()
        ]
        selected_tags = [
                batch.tags[i] for i in indices.tolist()
        ]

        return KVBatchMeta(
            partition_id = batch.partition_id,
            keys = selected_keys,
            tags = selected_tags
        )
    

    def _step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        """Run a single local update: sample one mini-batch and perform the full PPO pipeline once."""
        # 1. sample batch from replay buffer
        with marked_timer("gen", timing_raw, color="red"):
            self.on_sample_begin()
            batch, off_policy_metrics = self.replay_buffer.sample(
                global_steps=self.global_steps,
                partition_id="train",
                batch_size=sample_batch_size,
            )
            metrics.update(off_policy_metrics)
            batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            self.on_sample_end()

        # 2. [OPTIONAL] compute reward score with colocated reward model
        if self.reward_loop_manager.reward_loop_worker_handles is None:
            with marked_timer("reward", timing_raw, color="yellow"):
                batch = self._compute_reward_colocate(batch, metrics=metrics)

        # 3. balance batch across data parallel groups
        batch = self._balance_batch(batch, metrics=metrics)

        # 4. compute old_log_prob
        with marked_timer("old_log_prob", timing_raw, color="blue"):
            batch = self._compute_old_log_prob(batch, metrics=metrics)

        # 5. [OPTIONAL] compute ref_log_prob
        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, color="olive"):
                batch = self._compute_ref_log_prob(batch, metrics=metrics)

        # 6. [OPTIONAL] compute critic values
        if self.use_critic:
            with marked_timer("values", timing_raw, color="cyan"):
                batch = self._compute_values(batch, metrics=metrics)

        # 7. compute advantage and return
        with marked_timer("adv", timing_raw, color="brown"):
            batch = self._compute_advantage(batch, metrics=metrics)

        # Keep all rollout keys for metrics and TransferQueue cleanup after the step.
        batch = self._apply_cppo(batch)

        # 9. [OPTIONAL] update critic
        if self.use_critic:
            with marked_timer("update_critic", timing_raw, color="pink"):
                batch = self._update_critic(batch, metrics=metrics)

        # 10. update actor
        if self.config.trainer.critic_warmup <= self.global_steps:
            with marked_timer("update_actor", timing_raw, color="red"):
                self._update_actor(batch, metrics=metrics)

        return batch
