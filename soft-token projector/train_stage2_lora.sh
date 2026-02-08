#!/bin/bash

MODEL_PATH="./checkpoints/Meta-Llama-3-8B-Instruct"

PRETRAIN_ADAPTER="./checkpoints/domain_adapter_stage1/domain_adapter.bin"

DATA_PATH="./training_data/conversations.json"
DOMAIN_FEATURES_PATH="./training_data/domain_features.pkl"

OUTPUT_DIR="./checkpoints/domain_llama_stage2_lora"


python domain_personalization/train_domain_llama.py \
    --model_name_or_path ${MODEL_PATH} \
    --version llama3 \
    --data_path ${DATA_PATH} \
    --domain_features_path ${DOMAIN_FEATURES_PATH} \
    --domain_encoder DomainFeatureEncoder \
    --pretrain_domain_projector ${PRETRAIN_ADAPTER} \
    --use_domain_start_end True \
    --tune_domain_adapter False \
    --lora_enable True \
    --lora_r 64 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --lora_target_modules "q_proj,v_proj,k_proj,o_proj,gate_proj,up_proj,down_proj" \
    --fp16 True \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 2 \
    --learning_rate 5e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to tensorboard


