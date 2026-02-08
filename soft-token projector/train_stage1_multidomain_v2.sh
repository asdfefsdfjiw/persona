#!/bin/bash

export ASCEND_RT_VISIBLE_DEVICES=0


MODEL_PATH="meta-llama/Meta-Llama-3-8B-Instruct"


DATA_PATH="d:/Wangxf/UrbanGPT/training_data/stage1_training_data_qa_only.json"


DOMAIN_FEATURES_PATH="d:/Wangxf/UrbanGPT/domain_personalization/Graph/domain_embeddings_256.pt"


OUTPUT_DIR="checkpoints/multidomain_adapter_stage1_llama_v2"


echo "========================================="

echo "Base Model: ${MODEL_PATH}"
echo "Data: ${DATA_PATH}"
echo "Features: ${DOMAIN_FEATURES_PATH}"
echo "Output: ${OUTPUT_DIR}"
echo "========================================="

if [ ! -f "$DOMAIN_FEATURES_PATH" ]; then
    exit 1
fi

python domain_personalization/train_multidomain.py \
    --model_name_or_path ${MODEL_PATH} \
    --data_path ${DATA_PATH} \
    --domain_features_path ${DOMAIN_FEATURES_PATH} \
    --num_domains 3 \
    --similarity_threshold 0.6 \
    --tune_domain_adapter True \
    --fp16 False \
    --bf16 True \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 200 \
    --save_total_limit 2 \
    --learning_rate 2e-4 \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --max_grad_norm 1.0 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --report_to none
