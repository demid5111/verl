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

"""Select complete GRPO sessions for the synchronous actor update."""

from collections import defaultdict
from decimal import Decimal

import torch
import transfer_queue as tq
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.v1 import tq_schema
from verl.workers.config.actor import CPPOConfig


def select_session_rows(keys: list[str], scores: torch.Tensor, config: CPPOConfig) -> list[int]:
    """Rank sessions by their final trajectory, preserving rollout order and all selected turns."""
    if scores.ndim != 1 or len(keys) != scores.numel():
        raise ValueError("CPPO requires one score per trajectory.")
    if not torch.isfinite(scores).all():
        raise ValueError("CPPO requires finite scores.")

    groups: dict[str, dict[int, tuple[int, int]]] = defaultdict(dict)
    sessions = []
    for row, key in enumerate(keys):
        parsed = tq_schema.parse_trajectory_key(key)
        if parsed is None:
            raise ValueError(f"Invalid trajectory key: {key}")
        uid, session, turn = parsed
        sessions.append((uid, session))
        group = groups[uid]
        if session not in group or turn > group[session][0]:
            group[session] = (turn, row)

    # Preserve decimal boundaries, e.g. 10 sessions at rate 0.8 retain two.
    retain_rate = 1 - Decimal(str(config.pruning_rate))
    selected = set()
    for uid, group in groups.items():
        ids = list(group)
        k = max(1, int(len(ids) * retain_rate))
        rows = [row for _, row in group.values()]
        order = scores[rows].abs().argsort(descending=True, stable=True)
        selected.update((uid, ids[i]) for i in order[:k].tolist())
    return [i for i, session in enumerate(sessions) if session in selected]


def actor_batch(batch: KVBatchMeta, config: CPPOConfig) -> KVBatchMeta:
    """Build a training view without removing any rollout keys from TransferQueue."""
    data = tq.kv_batch_get(
        keys=batch.keys, partition_id=batch.partition_id, select_fields=["advantages", "response_mask"]
    ).to_padded_tensor()
    # GRPO broadcasts one score to every valid token. Fully masked rows contribute zero.
    mask = data["response_mask"].bool()
    first_valid = mask.int().argmax(dim=-1, keepdim=True)
    scores = data["advantages"].gather(1, first_valid).squeeze(1).masked_fill(~mask.any(dim=-1), 0)
    indices = select_session_rows(batch.keys, scores, config)
    return batch.select_keys([batch.keys[i] for i in indices])
