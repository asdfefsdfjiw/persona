
MODEL_PATH="/home/ma-user/work/llama3-8b-instruct"


DATA_PATH="/home/ma-user/work/Soft-token/stage1_training_data_v2.json"

DOMAIN_FEATURES_PATH="newGraph/domain_embeddings_paper_kw.pt"

OUTPUT_DIR="./checkpoints/multidomain_adapter_stage1_llama_v3"



mkdir -p ${OUTPUT_DIR}

python domain_personalization/train_multidomain.py \
    --model_name_or_path ${MODEL_PATH} \
    --data_path ${DATA_PATH} \
    --domain_features_path ${DOMAIN_FEATURES_PATH} \
    --num_domains 3 \
    --similarity_threshold 0.55 \
    --tune_domain_adapter True \
    --fp16 False \
    --bf16 False \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs 5 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 2000 \
    --save_total_limit 1 \
    --learning_rate 1e-3 \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --report_to none


