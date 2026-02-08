#!/bin/bash

export ASCEND_RT_VISIBLE_DEVICES=0

MODEL_PATH="meta-llama/Meta-Llama-3-8B-Instruct"
STAGE1_ADAPTER_PATH="checkpoints/multidomain_adapter_stage1_llama_v2/multidomain_adapter.bin"

DATA_PATH="d:/Wangxf/UrbanGPT/training_data/stage1_training_data_qa_only.json"

DOMAIN_FEATURES_PATH="d:/Wangxf/UrbanGPT/domain_personalization/Graph/domain_embeddings_256.pt"

OUTPUT_DIR="checkpoints/multidomain_lora_stage2_llama_v2"



if [ ! -f "$STAGE1_ADAPTER_PATH" ]; then
    echo "no file ${STAGE1_ADAPTER_PATH}"
    exit 1
fi

python domain_personalization/train_multidomain.py \
    --model_name_or_path ${MODEL_PATH} \
    --stage1_adapter_path ${STAGE1_ADAPTER_PATH} \
    --data_path ${DATA_PATH} \
    --domain_features_path ${DOMAIN_FEATURES_PATH} \
    --num_domains 3 \
    --similarity_threshold 0.6 \
    --tune_domain_adapter False \
    --lora_enable True \
    --lora_r 64 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --lora_target_modules "q_proj,v_proj,k_proj,o_proj,gate_proj,up_proj,down_proj" \
    --fp16 False \
    --bf16 True \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs 2 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 2 \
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
