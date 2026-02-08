#!/bin/bash

MODEL_PATH="meta-llama/Meta-Llama-3-8B-Instruct"

DATA_PATH="./training_data/conversations.json"
DOMAIN_FEATURES_PATH="./training_data/domain_features.pkl"

OUTPUT_DIR="./checkpoints/multidomain_adapter_stage1_llama"


python domain_personalization/train_multidomain.py \
    --model_name_or_path ${MODEL_PATH} \
    --data_path ${DATA_PATH} \
    --domain_features_path ${DOMAIN_FEATURES_PATH} \
    --num_domains 3 \
    --similarity_threshold 0.6 \
    --tune_domain_adapter True \
    --fp16 False \
    --bf16 False \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs 5 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 1 \
    --learning_rate 1e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --max_grad_norm 1.0 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --report_to none

echo "========================================="
echo "✓ Stage 1 training complete!"
echo "Multi-Domain Adapter saved to: ${OUTPUT_DIR}/multidomain_adapter.bin"
echo "========================================"
