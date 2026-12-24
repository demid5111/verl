# GRPO with Hebbian Importance-Driven Update (HIDU) and CPPO

Last updated: 12/24/2026.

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

Every $n$ training steps, HIDU uses the cosine similarity between each Transformer block’s input and output to calculate its importance. It averages the scores across micro-batches and ranks the blocks by importance. HIDU keeps the top $k$ blocks active and freezes the rest.

### Data efficiency

Before the model update, CPPO prunes completions according to the selected metric. With the `largest` metric, CPPO retains the completions with the highest absolute advantages.

For a group of $G$ completions and a pruning rate $P$, CPPO calculates the number of completions to retain using the following formula and rounds the result down to an integer.

$$
k = G(1-P), P \in [0, 1),
$$

![HIDU and CPPO workflow](/docs/hidu_cppo/imgs/scheme_hidu_cppo.png)

## HIDU and CPPO hyperparameters

- `final_index_for_hebb` determines how many Transformer blocks at the start of the model use Hebbian learning.
- `weight_importance_iterations` sets the number of training steps between importance evaluations.
- `selection_ratio` specifies the fraction of active Transformer blocks to retain at each selection step.
- `metric` selects the pruning strategy (`largest`, `smallest`, or `random`).
- `pruning_rate` specifies the fraction of completions to discard.
- `pruning_per_prompt` controls whether CPPO applies pruning separately to each prompt.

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
