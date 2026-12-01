#!/bin/bash

set -e

export MASTER_ADDR=10.16.201.249
export MASTER_PORT=29500


unset HCCL_HOST_SOCKET_PORT_RANGE
unset HCCL_NPU_SOCKET_PORT_RANGE

export HCCL_IF_BASE_PORT=51000
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

torchrun \
    --nnodes=1 \
    --nproc_per_node=8 \
    --node_rank=0 \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    training_code/train_matterchat_stage2_reimpl.py \
    --config config/train_stage2_mace_omat.yaml \
    2>&1 | tee -a ./checkpoints/matterchat_stage2_mace/stage2_mace_omat/node0_stage2.log
