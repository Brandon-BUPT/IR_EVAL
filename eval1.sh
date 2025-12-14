# ================= 配置区域 =================
export HF_ENDPOINT="https://hf-mirror.com"
export HF_TOKEN="${HF_TOKEN}"
MODEL="qwen2"
BATCH_SIZE=512
# 修正变量写法，去掉多余的花括号
OUTPUT_DIR="results/results_${MODEL}"

# 创建日志文件夹
mkdir -p logs/$MODEL

# 定义任务列表
# 任务组 1 (跑在 GPU 0)
TASKS_GPU0=(
    "biology" 
    "earth_science" 
    "economics" 
    "pony" 
    "psychology" 
    "robotics"
)

# 任务组 2 (跑在 GPU 1)
TASKS_GPU1=(
    "stackoverflow" 
    "sustainable_living" 
    "aops" 
    "leetcode" 
    "theoremqa_theorems" 
    "theoremqa_questions"
)

# ================= 定义执行函数 =================
run_on_gpu() {
    local gpu_id=$1
    shift # 移除第一个参数(gpu_id)，剩下的就是任务数组
    local tasks=("$@")

    echo "🚀 [GPU $gpu_id] 进程启动，分配任务数: ${#tasks[@]}"

    for task in "${tasks[@]}"; do
        echo "▶️  [GPU $gpu_id] 正在运行: $task ..."
        
        # 记录开始时间
        start_time=$(date +%s)

        # 核心命令
        # 1. 修正了 log 文件名末尾多余的引号
        # 2. 指定 CUDA_VISIBLE_DEVICES 为当前函数的 gpu_id
        CUDA_VISIBLE_DEVICES=$gpu_id python run.py \
            --task "$task" \
            --model "$MODEL" \
            --output_dir "$OUTPUT_DIR" \
            --encode_batch_size "$BATCH_SIZE" \
            > "logs/$MODEL/${task}_gpu${gpu_id}.log" 2>&1
        
        # 修正逻辑：立即捕获 Python 的退出码
        exit_code=$?

        # 计算耗时
        end_time=$(date +%s)
        duration=$((end_time - start_time))

        # 使用捕获的 exit_code 进行判断
        if [ $exit_code -eq 0 ]; then
            echo "✅ [GPU $gpu_id] 完成: $task (耗时 ${duration}s)"
        else
            echo "❌ [GPU $gpu_id] 失败: $task (代码: $exit_code, 请查看 logs/$MODEL/${task}_gpu${gpu_id}.log)"
        fi
    done
    
    echo "🎉 [GPU $gpu_id] 所有分配任务已完成！"
}

# ================= 开始并行执行 =================

echo "开始并行评测..."
echo "模型: $MODEL"
echo "输出目录: $OUTPUT_DIR"
echo "日志目录: logs/$MODEL/"
echo "----------------------------------------"

# 1. 在后台启动 GPU 0 的任务
run_on_gpu 0 "${TASKS_GPU0[@]}" &

# 2. 在后台启动 GPU 1 的任务
run_on_gpu 1 "${TASKS_GPU1[@]}" &

# 3. 挂起脚本，直到上述两个后台进程都结束
wait

echo "----------------------------------------"
echo "✅ 所有 GPU 任务执行完毕！"