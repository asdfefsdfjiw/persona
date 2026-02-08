#!/bin/bash
# Soft-Token Ablation Study - Experiment Launcher
# Tests different numbers of soft tokens: {1, 2, 4, 8, 16}

BASE_MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
DATA_PATH="./training_data/conversations.json"
DOMAIN_FEATURES_PATH="newGraph/domain_embeddings_paper_kw.pt"
OUTPUT_BASE_DIR="./checkpoints/ablation_soft_tokens"

# Common hyperparameters
EPOCHS=5
BATCH_SIZE=4
GRAD_ACCUM=4
LR="1e-3"

# Array of token counts to test
TOKEN_COUNTS=(1 2 4 8 16)

echo "========================================"
echo "Soft-Token Ablation Study"
echo "Testing N = {1, 2, 4, 8, 16}"
echo "========================================"

for NUM_TOKENS in "${TOKEN_COUNTS[@]}"; do
    echo ""
    echo "========================================" 
    echo "Experiment: NUM_SOFT_TOKENS = $NUM_TOKENS"
    echo "========================================"
    
    OUTPUT_DIR="${OUTPUT_BASE_DIR}/num_tokens_${NUM_TOKENS}"
    mkdir -p ${OUTPUT_DIR}
    
    # Log file for this experiment
    LOG_FILE="${OUTPUT_DIR}/training.log"
    
    echo "Output: ${OUTPUT_DIR}"
    echo "Log: ${LOG_FILE}"
    
    python domain_personalization/train_multidomain.py \
        --model_name_or_path ${BASE_MODEL} \
        --data_path ${DATA_PATH} \
        --domain_features_path ${DOMAIN_FEATURES_PATH} \
        --num_domains 3 \
        --num_soft_tokens ${NUM_TOKENS} \
        --similarity_threshold 0.6 \
        --tune_domain_adapter True \
        --fp16 False \
        --bf16 True \
        --output_dir ${OUTPUT_DIR} \
        --num_train_epochs ${EPOCHS} \
        --per_device_train_batch_size ${BATCH_SIZE} \
        --gradient_accumulation_steps ${GRAD_ACCUM} \
        --evaluation_strategy "no" \
        --save_strategy "epoch" \
        --save_total_limit 1 \
        --learning_rate ${LR} \
        --weight_decay 0. \
        --warmup_ratio 0.03 \
        --lr_scheduler_type "cosine" \
        --logging_steps 10 \
        --tf32 True \
        --model_max_length 2048 \
        --gradient_checkpointing True \
        --dataloader_num_workers 4 \
        --report_to "none" \
        2>&1 | tee ${LOG_FILE}
    
    echo "✓ Completed N=${NUM_TOKENS}"
    echo ""
done

echo "========================================"
echo "All ablation experiments completed!"
echo "Results saved to: ${OUTPUT_BASE_DIR}"
echo "========================================"

# Generate summary
echo ""
echo "Generating results summary..."
python domain_personalization/analyze_ablation_results.py \
    --results_dir ${OUTPUT_BASE_DIR} \
    --output_file ${OUTPUT_BASE_DIR}/ablation_summary.json
