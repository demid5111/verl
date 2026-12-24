#!/usr/bin/env bash
set -x

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
ROOT_DIR=$( dirname -- $( dirname -- $( dirname -- "${SCRIPT_DIR}")))

# ==================== 0. EXP INFO ====================
ALGORITHM_NAME='GRPO'
MODEL_ID='Qwen3.5-4b'
TYPE_EXPERIMENT='hidu_cppo'
PARALLELISM_MODE='tp4_pp2'
DATA_FOLDER_PATH="/home/data"
TEMP_FOLDER_PATH="${DATA_FOLDER_PATH}/tmp"

# =================== 1.  RAY CLEAN =================== 
echo "Cleaning up old Ray processes..."
ray stop --force || true
sleep 5
rm -rf /cache/ray_tmp/* || true
pkill -9 -f raylet || true
pkill -9 -f plasma_store || true
pkill -9 -f gcs_server || true
echo "Waiting 5s for NPU to release resources..."
sleep 5
# =====================================================

# ==================== 2. PATCHING ====================
cp -r patch/megatron/pipeline_parallel/* ../Megatron-LM/megatron/core/pipeline_parallel/
cp patch/megatron_bridge/qwen_vl/modelling_qwen3_vl/transformer_block.py ../Megatron-Bridge/src/megatron/bridge/models/qwen_vl/modeling_qwen3_vl/transformer_block.py
cp patch/mindspeed/core/memory/common.py ../MindSpeed/mindspeed/core/memory/

export PYTHONPATH="${ROOT_DIR}/Megatron-Bridge/src":${PYTHONPATH}:"${ROOT_DIR}/Megatron-Bridge"
export MEGATRON_BRIDGE_ROOT="${ROOT_DIR}/Megatron-Bridge"
python3 patch/megatron/megatron_bridge_patch.py
# =====================================================

# ======================= 3. ENV ======================
export GLOO_SOCKET_IFNAME=enp67s0f5
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
export NCCL_ALGO=Ring
export NCCL_COLLNET_ENABLE=0
export VLLM_BATCH_INVARIANT=0
export VLLM_ASCEND_ENABLE_FLASHCOMM1=0
export MULTI_STREAM_MEMORY_REUSE=2
export TASK_QUEUE_ENABLE=0
export ASCEND_LAUNCH_BLOCKING=0
export ACLNN_CACHE_LIMIT=100000
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-garbage_collection_threshold:0.8}
export CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_USE_V1=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export ACL_OP_COMPILER_CACHE_DIR=${ACL_OP_COMPILER_CACHE_DIR}
export HCCL_EXEC_TIMEOUT=7200
export HCCL_IF_BASE_PORT=64000
export ACL_DEVICE_SYNC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export TORCH_DIST_TIMEOUT=3600
unset HCCL_OP_EXPANSION_MODE
export RAY_DEBUG_LOGS=0
export ASCEND_GLOBAL_LOG_LEVEL=3
export HYDRA_FULL_ERROR=1
export RAY_gcs_server_rpc_server_thread_num=32
export RAY_gcs_server_request_timeout_seconds=1200
export RAY_timeout_ms=120000
export RAY_worker_register_timeout_seconds=1200
export RAY_USAGE_STATS_ENABLED=0
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export TRANSFORMERS_VERBOSITY="error"
export PYTHONUNBUFFERED=1
# =====================================================

# ===================== 4. PARAMETERS =================
NNODES=1
NTRAINED_GPUS_PER_NODE=8
NPUS_PER_NODE=8
EXPERIMENTS_NAME="${ALGORITHM_NAME}_${MODEL_ID}_${PARALLELISM_MODE}_${TYPE_EXPERIMENT}"
MASTER_NODE_IP="localhost"

MODEL_PATH="${DATA_FOLDER_PATH}/models/qwen/3.5/4b"
TRAIN_DATASET="${DATA_FOLDER_PATH}/datasets/geo3k/train.parquet"
TEST_DATASET="${DATA_FOLDER_PATH}/datasets/geo3k/test.parquet"
DEFAULT_LOCAL_DIR="${DATA_FOLDER_PATH}/ckpt/${EXPERIMENTS_NAME}"

PROJECT_NAME="${ALGORITHM_NAME}_${MODEL_ID}" 

TRAIN_BATCH_SIZE=16
PPO_MINI_BATCH_SIZE=8
MAX_PROMPT_LENGTH=2048
MIN_PROMPT_LENGTH=0
MAX_RESPONSE_LENGTH=2048
DATA_FILTER_WORKERS=0
PPO_MAX_TOKEN_LEN_PER_GPU=4096

ACTOR_LR=1e-6
PPO_EPOCHS=1
CLIP_RATIO=0.2
GRAD_CLIP=1.0

MEGATRON_TP=4
MEGATRON_PP=2
MEGATRON_CP=1
MEGATRON_EP=1
MEGATRON_ETP=1

ROLLOUT_TP=4
ROLLOUT_GPU_MEM_UTIL=0.55
ROLLOUT_N=16
ROLLOUT_MAX_NUM_SEQS=64
ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192
ROLLOUT_TEMPERATURE=1
ROLLOUT_TOP_P=0.99
ROLLOUT_IGNORE_EOS=False
ENFORCE_EAGER=True

TOTAL_EPOCHS=1
SAVE_FREQ=1000
VAL_FREQ=10
VAL_BEFORE_TRAIN=False

LOG_MAX_SIZE_MB=200
VERL_STEP_LOG_MAX_SIZE_MB=20

MAX_MODEL_LEN=4096
export NODE_RANK=0
export MASTER_ADDR="${VC_WORKER_HOSTS%%,*}"
export MASTER_PORT=6167
DASHBOARD_PORT=8191

pip freeze
# =====================================================

DATA=(
    data.train_files=${TRAIN_DATASET}
    data.val_files=${TEST_DATASET}
    data.image_key=images
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    +data.min_prompt_length=${MIN_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.filter_overlong_prompts=True
    data.truncation='error'
    data.shuffle=True
    data.filter_overlong_prompts_workers=${DATA_FILTER_WORKERS}
)

TRANSFER=(
    transfer_queue.enable=True
    transfer_queue.backend.SimpleStorage.total_storage_size=10000
)

MODEL=(
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.model.trust_remote_code=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.clip_ratio=${CLIP_RATIO}
    actor_rollout_ref.actor.optim.clip_grad=${GRAD_CLIP}
    actor_rollout_ref.actor.ppo_epochs=${PPO_EPOCHS}
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.calculate_entropy=False
    actor_rollout_ref.actor.megatron.use_mbridge=True
    actor_rollout_ref.actor.megatron.use_remove_padding=False
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${MEGATRON_TP}
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${MEGATRON_PP}
    actor_rollout_ref.actor.megatron.context_parallel_size=${MEGATRON_CP}
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=${MEGATRON_EP}
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=${MEGATRON_ETP}
    actor_rollout_ref.actor.megatron.param_offload=False
    actor_rollout_ref.actor.megatron.optimizer_offload=False
    actor_rollout_ref.actor.megatron.dtype=bfloat16
    actor_rollout_ref.actor.checkpoint.strict=False
    actor_rollout_ref.actor.checkpoint.save_contents="['model', 'extra']"
    ++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=auto
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_naive_l2norm=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=block
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=32
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=1
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=False
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_precision_aware_optimizer=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True
    ++actor_rollout_ref.actor.megatron.override_transformer_config.deterministics_mode=True
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.dtype=bfloat16
    actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE}
    actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P}
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS}
    actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS}
    actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER}
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096
    actor_rollout_ref.rollout.ignore_eos=${ROLLOUT_IGNORE_EOS}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
    +actor_rollout_ref.rollout.cudagraph_capture_sizes=[1,16,32,64,96,128]
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${MEGATRON_TP}
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=${MEGATRON_PP}
    actor_rollout_ref.ref.megatron.context_parallel_size=${MEGATRON_CP}
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=${MEGATRON_EP}
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=${MEGATRON_ETP}
    actor_rollout_ref.ref.megatron.param_offload=True
    
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.balance_batch=True
    trainer.logger='["console"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXPERIMENTS_NAME}
    trainer.n_gpus_per_node=${NTRAINED_GPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.device=npu
    trainer.default_local_dir=${DEFAULT_LOCAL_DIR}
    trainer.val_before_train=${VAL_BEFORE_TRAIN}
    trainer.rollout_data_dir=null
    trainer.save_freq=${SAVE_FREQ}
    trainer.test_freq=${VAL_FREQ}
    trainer.total_epochs=${TOTAL_EPOCHS}
    trainer.v1.sampler.sync_refill_failed_groups=True
)

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)

EXTRA=(
    model_engine=megatron
)

HIDU_CPPO=(
    +algorithm.cppo.pruning_rate=0.50
    +algorithm.cppo.metric=largest
    ++actor_rollout_ref.actor.megatron.hidu_config.final_index_for_hebb=16
    ++actor_rollout_ref.actor.megatron.hidu_config.selection_ratio=0.1
    ++actor_rollout_ref.actor.megatron.hidu_config.weight_importance_iterations=2
    ++actor_rollout_ref.actor.megatron.hidu_config.num_hidden_layers=32
    ++actor_rollout_ref.actor.megatron.hidu_config.is_hidu_enabled=True
)


if [ "${NODE_RANK}" = "0" ]; then
    echo "Starting Ray HEAD node on ${MASTER_NODE_IP}"
    ray start --head --node-ip-address=${MASTER_NODE_IP} --port=${MASTER_PORT} --dashboard-host=0.0.0.0 --dashboard-port=${DASHBOARD_PORT} --resources='{"NPU": '${NPUS_PER_NODE}'}'
    while true; do
        ray_status_output=$(ray status)
        npu_count=$(echo "${ray_status_output}" | grep -oP '(?<=/)\d+\.\d+(?=\s*NPU)' | head -n 1)
        npu_count_int=$(echo "${npu_count}" | awk '{print int($1)}')
        device_count=$((npu_count_int / NPUS_PER_NODE))

        if [ "${device_count}" -eq "${NNODES}" ]; then 
            echo "Ray cluster ready: ${device_count} nodes"
            ray status

            python3 -m verl.trainer.main_ppo \
                "${DATA[@]}"      \
                "${MODEL[@]}"     \
                "${ACTOR[@]}"     \
                "${ROLLOUT[@]}"   \
                "${REF[@]}"       \
                "${TRAINER[@]}"   \
                "${EXTRA[@]}"     \
                "${ALGORITHM[@]}" \
                "${TRANSFER[@]}"  \
                "${HIDU_CPPO[@]}"  \
                "$@"
            break
        fi
        sleep 10
    done
else
    while true; do
        sleep 5
        ray start \
        --node-ip-address=${MASTER_NODE_IP} \
        --address=${MASTER_ADDR}:${MASTER_PORT} \
        --resources='{"NPU": '${NPUS_PER_NODE}'}'

        if ray status; then
            echo "Worker connected to Ray cluster"
            break
        fi

        echo "Failed to connect Ray head, retrying..."
        sleep 10
    done
fi
