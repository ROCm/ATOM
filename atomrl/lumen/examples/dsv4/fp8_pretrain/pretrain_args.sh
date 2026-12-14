# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Megatron arguments of the DSV4-Flash pretraining recipe for ../pretrain_dsv4_megatron.py, as PRETRAIN_ARGS.
# Sourced by run_pretrain.sh. Paths are the container's: the Hugging Face checkpoint (tokenizer and hash-routing
# table) at /model, the indexed datasets at /data, the shared run directory at /runs.
#
# The model flags are ../dsv4_flash_megatron_args.sh, changed where AtomRL's DSV4 engine builds a different
# TransformerConfig, so that a pretrained checkpoint continues into RL unchanged: the router in FP32 with
# sqrtsoftplus scores and no --moe-router-pre-softmax, and the engine's attention head size, fusion switches and
# compress ratios. Pretraining adds two things of the DSV4 report that RL leaves off: the sequence-wise balance
# loss (weight 1e-4), and the MTP layer, with loss weight 0.3 until the lr starts to decay and 0.1 from then on.
# A constant lr never starts to decay, so the runs that continue past the main run's decay set
# MTP_LOSS_WEIGHT=0.1. The C4 layers start dense (every visible compressed row, indexer frozen), as the DSV4
# report's early pretraining; CSA_MODE=warmup (indexer only, INDEXER_LOSS_COEFF > 0) and CSA_MODE=sparse continue
# from a checkpoint.
# The tokenizer is the checkpoint's: NullTokenizer adds an EOD id and pads the vocabulary to 129312, RL has 129280.
# --vocab-size stays, since the hash-routing table tid2eid is indexed with it.
#
# The optimizer is Megatron-Bridge's DSV4 Adam recipe, the DSV4 report's AdamW settings applied to every parameter,
# with the warmup shortened to the run length and FP32 Adam moments like RL.
#
# Checkpoints hold the model only, at the last step: the runs that start from one (LOAD_RUN) take a fresh optimizer
# and lr schedule and count steps from 0 (--finetune), which also lets the optimizer cover other parameters when the
# CSA mode changes. SAMPLE_ISOLATION=1 keeps the samples of a sequence apart (Megatron's reset of attention and
# positions at each EOS, no loss on the EOS). USE_INDEXER_REPLAY=1 has the recomputation of a C4 layer in sparse
# mode take the top-k rows its first forward selected instead of selecting again.
#
# Reads RUN_ID, and optionally STEPS (100), SEED (1234), GBS (256), SEQ_LEN (4096), LR (2.7e-4), MIN_LR (2.7e-5),
# LR_DECAY_STYLE (cosine), WARMUP_STEPS (10), EVAL_INTERVAL (10), EVAL_ITERS (1), CSA_MODE (dense),
# INDEXER_LOSS_COEFF (0), MTP_LOSS_WEIGHT (0.3, the weight before the lr decays), SAMPLE_ISOLATION (0),
# USE_INDEXER_REPLAY (0), SAVE (0: no checkpoint), LOAD_RUN (unset: random init), DIST_TIMEOUT_MIN (180),
# EXIT_STEP (unset: stop after STEPS; a short run on the schedule of STEPS), PROFILE_STEPS and PROFILE_RANKS.
MODEL_DIR=/model
# The checkpoint's compress_ratios: one per layer, then the MTP layer's.
FULL_COMPRESS_RATIOS=(
  0 0 4 128 4 128 4 128 4 128 4 128 4 128 4 128 4 128 4 128 4 128
  4 128 4 128 4 128 4 128 4 128 4 128 4 128 4 128 4 128 4 128 4 0
)
# Single-node layer slices (NLAYERS=4 on one node with PP=2 PP_FIRST=3 PP_LAST=1 EP=4) keep the first NLAYERS
# ratios and the MTP layer's. The defaults are the full 4-node runs.
NLAYERS=${NLAYERS:-43}
COMPRESS_RATIOS=("${FULL_COMPRESS_RATIOS[@]:0:$NLAYERS}" "${FULL_COMPRESS_RATIOS[43]}")
PP=${PP:-4} PP_FIRST=${PP_FIRST:-11} PP_LAST=${PP_LAST:-10} EP=${EP:-8}
STEPS=${STEPS:-100}

PRETRAIN_ARGS=(
  --transformer-impl local --disable-jit-fuser
  --spec atomrl.lumen.models.dsv4.megatron.spec get_dsv4_spec
  --num-layers "$NLAYERS" --hidden-size 4096 --ffn-hidden-size 2048 --num-attention-heads 64
  --kv-channels 512
  --disable-bias-linear --normalization RMSNorm --norm-epsilon 1e-6 --swiglu --no-bias-swiglu-fusion
  --activation-func-clamp-value 10
  --no-bias-dropout-fusion --no-masked-softmax-fusion --no-persist-layer-norm
  --untie-embeddings-and-output-weights --vocab-size 129280 --make-vocab-size-divisible-by 32
  --hidden-dropout 0.0 --attention-dropout 0.0 --attention-softmax-in-fp32
  --position-embedding-type rope --no-rope-fusion --rotary-base 10000 --rotary-scaling-factor 16
  --original-max-position-embeddings 65536 --beta-fast 32 --beta-slow 1
  --multi-latent-attention --q-lora-rank 1024 --kv-lora-rank 512 --qk-head-dim 512 --qk-pos-emb-head-dim 64
  --v-head-dim 512 --qk-layernorm
  --experimental-attention-variant dsv4 --dsv4-hc-mult 4 --dsv4-hc-sinkhorn-iters 20
  --dsv4-compress-ratios "${COMPRESS_RATIOS[@]}" --dsv4-compress-rope-theta 160000
  --dsv4-o-groups 8 --dsv4-o-lora-rank 1024 --dsv4-n-hash-layers 3 --dsv4-window-size 128
  --dsa-indexer-n-heads 64 --dsa-indexer-head-dim 128 --dsa-indexer-topk 512
  --num-experts 256 --moe-layer-freq 1
  --moe-ffn-hidden-size 2048 --moe-shared-expert-intermediate-size 2048 --moe-router-topk 6
  --moe-router-score-function sqrtsoftplus --moe-router-topk-scaling-factor 1.5 --moe-router-dtype fp32
  --moe-router-load-balancing-type seq_aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-enable-expert-bias
  --moe-token-dispatcher-type alltoall --moe-grouped-gemm
  --dsv4-tid2eid-checkpoint "$MODEL_DIR"
  --mtp-num-layers 1 --mtp-loss-scaling-factor "${MTP_LOSS_WEIGHT:-0.3}" --dsv4-mtp-loss-scaling-factor-after-lr-decay 0.1
  --dsv4-csa-mode "${CSA_MODE:-dense}" --dsa-indexer-loss-coeff "${INDEXER_LOSS_COEFF:-0}"

  --tensor-model-parallel-size 1 --pipeline-model-parallel-size "$PP" --expert-model-parallel-size "$EP"
  --expert-tensor-parallel-size 1
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1

  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$MODEL_DIR"
  --train-data-path /data/dapo_train_text_document --valid-data-path /data/dapo_valid_text_document
  --data-cache-path "/runs/data_cache/${RUN_ID:?RUN_ID}" --num-workers 0
  --seq-length "${SEQ_LEN:-4096}" --max-position-embeddings "${SEQ_LEN:-4096}"
  --micro-batch-size 1 --global-batch-size "${GBS:-256}" --seed "${SEED:-1234}"

  --train-iters "$STEPS" --lr "${LR:-2.7e-4}" --min-lr "${MIN_LR:-2.7e-5}" --lr-decay-style "${LR_DECAY_STYLE:-cosine}"
  --lr-warmup-iters "${WARMUP_STEPS:-10}" --lr-decay-iters "$STEPS"
  --optimizer adam --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-20 --weight-decay 0.1 --clip-grad 1.0
  --bf16 --use-distributed-optimizer --accumulate-allreduce-grads-in-fp32 --no-gradient-accumulation-fusion
  --optimizer-cpu-offload --optimizer-offload-fraction 1.0 --use-precision-aware-optimizer
  --use-torch-optimizer-for-cpu-offload --overlap-cpu-optimizer-d2h-h2d --exp-avg-dtype fp32 --exp-avg-sq-dtype fp32
  --no-pin-cpu-grads --no-pin-cpu-params

  --eval-interval "${EVAL_INTERVAL:-10}" --eval-iters "${EVAL_ITERS:-1}"
  --log-interval 1 --log-throughput --distributed-backend nccl --distributed-timeout-minutes "${DIST_TIMEOUT_MIN:-180}"
)
# Uneven first / last stages only make sense with a pipeline (PP=1 puts every layer on one stage).
if [ "$PP" -gt 1 ]; then
  PRETRAIN_ARGS+=(--decoder-first-pipeline-num-layers "$PP_FIRST" --decoder-last-pipeline-num-layers "$PP_LAST")
fi
if [ "${SAMPLE_ISOLATION:-0}" = 1 ]; then
  PRETRAIN_ARGS+=(--reset-attention-mask --reset-position-ids --eod-mask-loss --no-create-attention-mask-in-dataloader)
fi
if [ "${USE_INDEXER_REPLAY:-0}" = 1 ]; then
  PRETRAIN_ARGS+=(--use-indexer-replay)
fi
# run_pretrain.sh mounts the node's checkpoint directories at /ckpt and /load.
if [ "${SAVE:-0}" = 1 ]; then
  PRETRAIN_ARGS+=(--save /ckpt --save-interval "$STEPS" --no-save-optim --no-save-rng)
fi
if [ -n "${LOAD_RUN:-}" ]; then
  PRETRAIN_ARGS+=(--load /load --finetune)
fi
# PROFILE_STEPS="START END": PyTorch profiler over iterations [START, END) on PROFILE_RANKS (default "0"), one
# trace per rank under the run's log directory.
if [ -n "${PROFILE_STEPS:-}" ]; then
  read -r _ps _pe <<< "$PROFILE_STEPS"
  # shellcheck disable=SC2206
  PRETRAIN_ARGS+=(--profile --use-pytorch-profiler --profile-step-start "$_ps" --profile-step-end "$_pe"
    --profile-ranks ${PROFILE_RANKS:-0} --tensorboard-dir "/runs/logs/$RUN_ID/profile")
fi
if [ -n "${EXIT_STEP:-}" ]; then
  PRETRAIN_ARGS+=(--exit-interval "$EXIT_STEP")
fi
