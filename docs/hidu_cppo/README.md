# GRPO with Hebbian Importance-Driven Update (HIDU) and CPPO

Last updated: 12/29/2026.

## Algorithm overview

HIDU combines local learning with dynamic selection of Transformer blocks for training.

### Local learning

Before training, HIDU selects the first $N$ Transformer blocks for Hebbian learning. It updates their weights during the forward pass using a local learning rule. Excluding these blocks from backpropagation reduces memory use.

Let $\Psi$ denote the set of Transformer blocks and $\Omega$ the local learning rule. HIDU divides $\Psi$ into two subsets. The first, $H$, contains the blocks updated by $\Omega$. The second, $\Upsilon$, contains the remaining blocks, whose weights are updated using gradients from backpropagation.

#### Oja’s rule

HIDU uses Oja’s rule for $\Omega$. Let $w^{t}$ denote the neuron’s weight vector at step $t$, $x$ its input vector, and $y$ its output. The weight change before scaling by the learning rate $\eta$ is given by

$$
\Delta w^{t} = y \times (x - y \times w^{t})
$$

### Importance-driven updates

Every $n$ training steps, HiDU measures the angle between each block’s input and output vectors and divides it by $\pi$. It averages the scores over micro-batches and then across ranks that reported the block. Blocks with the largest scores remain active.

Each round retains `floor(active_blocks * selection_ratio)` candidates. Frozen blocks stay frozen. For example, with 32 blocks and a ratio of 0.1, the first round retains three blocks and the second retains zero.

### Completion pruning (CPPO)

CPPO is available only for the Megatron actor with synchronous GRPO. The combined example enables both HiDU and CPPO. GRPO computes advantages on the full rollout. CPPO then selects sessions for the actor update, before the trainer balances the selected trajectories across data-parallel workers. Rollout metrics, logging and TransferQueue cleanup use the full rollout.

For each prompt UID, let $G$ be the number of completed sessions and $P$ the pruning rate. CPPO keeps

$$
k = \max(1, \lfloor G(1-P)\rfloor), \quad 0 \le P < 1.
$$

CPPO keeps the sessions with the largest absolute GRPO advantages, using the final trajectory of each session. Fully masked responses receive zero. All turns of a selected session stay together in the selection and retain their original order. Ties are resolved by first appearance in the rollout.

![HIDU and CPPO workflow](imgs/scheme_hidu_cppo.png)

## HIDU and CPPO hyperparameters

Set HiDU parameters under `actor_rollout_ref.actor.megatron.hidu_config`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `is_hidu_enabled` | `false` | Enable HiDU for the Megatron actor. |
| `num_hidden_layers` | `32` | Set this positive integer to the model’s decoder block count. |
| `final_index_for_hebb` | `8` | Number of initial blocks eligible for Hebbian updates, from zero to `num_hidden_layers` inclusive. |
| `weight_importance_iterations` | `1` | Positive number of training steps between selections. |
| `selection_ratio` | `0.1` | Fraction of remaining candidates to retain, in (0, 1]. |
| `top_p` | `null` | Reserved for future use. The current selector ignores this value. |

- `actor_rollout_ref.actor.cppo.enabled` defaults to `false`. Enabling it requires `trainer.v1.trainer_mode=sync` and `algorithm.adv_estimator=grpo`.
- `actor_rollout_ref.actor.cppo.pruning_rate` defaults to 0.5. Zero bypasses pruning.

## Megatron experiments

Use `model_engine=megatron` with `actor_rollout_ref.actor.megatron.hidu_config.is_hidu_enabled=true` and `actor_rollout_ref.actor.cppo.enabled=true` for the combined run. The example keeps eight of sixteen sessions per prompt. To compare against HiDU alone, set the CPPO flag to false and use a separate experiment name.

The metric `cppo/retained_trajectory_fraction` reports the fraction of rollout rows sent to the actor. This can differ from the fraction of sessions retained for multi-turn rollouts.

With `fixed_trajectory`, the optimizer window still uses `ppo_mini_batch_size * rollout.n`. Pruning can reduce the number of optimizer updates per epoch. For comparisons that keep the number of prompts per optimizer step fixed, use `trainer.v1.mini_batch_mode=fixed_sample` in both runs.

Run the following scripts only on dedicated machines. They stop Ray processes and overwrite files in sibling checkouts.

## Run the baseline
Update the paths in `examples/grpo_trainer/run_qwen3_5_4b_baseline_megatron.sh`.

```bash
bash examples/grpo_trainer/run_qwen3_5_4b_baseline_megatron.sh
```

## Run HIDU + CPPO
Update the paths in `examples/grpo_trainer/run_qwen3_5_4b_hidu_cppo_megatron.sh`.

```bash
bash examples/grpo_trainer/run_qwen3_5_4b_hidu_cppo_megatron.sh
```

## Resume HiDU training

Keep the default actor checkpoint contents (`model`, `optimizer`, `extra`) and the same HiDU settings.
The actor saves the ordered candidates and Hebbian layer range in `extra/hidu_state.json`.
An empty candidate list keeps all transformer blocks frozen after resume.

For older checkpoints saved without the optimizer, add `actor_rollout_ref.actor.checkpoint.load_contents="['model', 'extra']"` to the launch overrides for the first resume.
The optimizer starts fresh. If the HiDU file is missing, the worker logs a warning and starts selection from all blocks.
