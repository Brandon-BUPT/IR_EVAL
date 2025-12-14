#!/usr/bin/env bash
set -euo pipefail

# ================= 配置区域 =================
export HF_ENDPOINT="https://hf-mirror.com"

: "${HF_TOKEN:?HF_TOKEN is not set}"

MODEL="qwen2"
BATCH_SIZE=512
OUTPUT_DIR="results/results_${MODEL}"

# 🔥 只改这一行就能换 GPU（如 0 / 1 / 0,1）
CUDA_VISIBLE_DEVICES="0"
export CUDA_VISIBLE_DEVICES

mkdir -p logs/$MODEL

# ================= 所有任务集中 =================
TASKS=(
    "pony"                     # 7.89k
    "theoremqa_theorems"        # 23.8k
    "economics"                # 50.2k
    "psychology"               # 52.8k
    "biology"                  # 57.4k
    "sustainable_living"       # 60.8k
    "robotics"                 # 62k
    "stackoverflow"            # 107k
    "earth_science"            # 121k
    "aops"                     # 188k
    "theoremqa_questions"      # 188k
    "leetcode"                 # 414k
)

# ================= 顺序执行 =================

echo "========================================"
echo "模型: $MODEL"
echo "使用 GPU: $CUDA_VISIBLE_DEVICES"
echo "任务数: ${#TASKS[@]}"
echo "========================================"

for task in "${TASKS[@]}"; do
    echo "▶️  运行任务: $task"
    start_time=$(date +%s)

    python run.py \
        --task "$task" \
        --model "$MODEL" \
        --output_dir "$OUTPUT_DIR" \
        --encode_batch_size "$BATCH_SIZE" \
        > "logs/$MODEL/${task}.log" 2>&1

    exit_code=$?

    end_time=$(date +%s)
    duration=$((end_time - start_time))

    if [ $exit_code -eq 0 ]; then
        echo "✅ 完成: $task (${duration}s)"
    else
        echo "❌ 失败: $task (code=$exit_code)"
    fi
done

echo "========================================"
echo "✅ 所有任务执行完毕！"
