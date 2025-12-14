#!/bin/bash

# ===============================================
# 🚀 BRIGHT Hard Query 批量分析启动脚本
# -----------------------------------------------
# 作者: AI Assistant
# 用途: 运行 Python 脚本，批量分析指定结果目录下的所有子任务。
#       并使用国内镜像加速数据集加载。
# ===============================================

# --- 1. 配置国内镜像加速 (可选, 推荐) ---
echo "✅ 设置 Hugging Face 国内镜像加速..."
export HF_ENDPOINT="https://hf-mirror.com"

# --- 2. 配置参数 ---

# 你的 Python 脚本名称
PYTHON_SCRIPT="get_hard.py"




RESULTS_ROOTS=(
    "/data/hzj/RAG/BRIGHT/results/results_qwen2"
    "/data/hzj/RAG/BRIGHT/results/results_qwen"
)

# 定义 Hard Query 的 Top-K 阈值 (例如，Top 10 未命中则判定为 Hard)
TOP_K=10

# Hugging Face 数据集的缓存目录
CACHE_DIR="/data/hzj/RAG/BRIGHT/cache"
echo "---"
echo "启动分析任务配置:"
echo "结果目录: $RESULTS_ROOT"
echo "Top-K 阈值: $TOP_K"
echo "缓存目录: $CACHE_DIR"
echo "---"



for RESULTS_ROOT in "${RESULTS_ROOTS[@]}"; do
    # --- 4. 执行 Python 脚本 ---
    echo "▶️ 正在执行根目录$RESULTS_ROOT"
    python "$PYTHON_SCRIPT" \
    --results_root "$RESULTS_ROOT" \
    --top_k "$TOP_K" \
    --cache_dir "$CACHE_DIR"
done



