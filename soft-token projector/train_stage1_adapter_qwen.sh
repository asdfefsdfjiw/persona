#!/bin/bash
MODEL_PATH="data/Qwen2.5-3B-Instruct"


DATA_PATH="./training_data/conversations.json"
DOMAIN_FEATURES_PATH="./training_data/domain_features.pkl"

OUTPUT_DIR="./checkpoints/domain_adapter_stage1_qwen"



python domain_personalization/train_domain_llama.py \
    --model_name_or_path ${MODEL_PATH} \
    --version qwen2.5 \
    --data_path ${DATA_PATH} \
    --domain_features_path ${DOMAIN_FEATURES_PATH} \
    --domain_encoder DomainFeatureEncoder \
    --tune_domain_adapter True \
    --use_domain_start_end True \
    --fp16 True \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs 5 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 2 \
    --learning_rate 2e-3 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to tensorboard

echo "========================================="
