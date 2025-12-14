import os
import argparse
import json
from datasets import load_dataset
from tqdm import tqdm

# 定义支持的任务列表，用于从文件名匹配任务
VALID_TASKS = [
    'biology', 'earth_science', 'economics', 'pony', 'psychology', 'robotics',
    'stackoverflow', 'sustainable_living', 'aops', 'leetcode', 
    'theoremqa_theorems', 'theoremqa_questions'
]

def load_data(task, cache_dir='cache', long_context=False):
    """
    加载原始数据集和文档库 (Corpus)。
    根据参考脚本逻辑，区分 documents 和 long_documents。
    """
    try:
        # 1. 加载查询 (Examples)
        # 参考脚本逻辑：默认加载 'examples'
        examples = load_dataset('xlangai/bright', 'examples', cache_dir=cache_dir)[task]
        
        # 2. 加载文档库 (Corpus)
        # 🎯 核心修改：根据 long_context 选择对应的文档子集
        doc_subset = 'long_documents' if long_context else 'documents'
        print(f"  [Info] Loading corpus subset: {doc_subset}")
        
        corpus = load_dataset('xlangai/bright', doc_subset, cache_dir=cache_dir)[task]
        
        # 3. 构建文档存储字典 {id: content}
        # 🎯 核心修改：参考脚本中使用的是 'content' 字段，而非 'text'
        document_store = {}
        for doc in corpus:
            document_store[doc['id']] = doc['content']
            
        gold_key = 'gold_ids_long' if long_context else 'gold_ids'
        
        return examples, gold_key, document_store
    except Exception as e:
        print(f"  [Error] Failed to load dataset for {task}: {e}")
        return None, None, None

def analyze_single_folder(folder_path, task_name, is_long_context, top_k, cache_dir):
    """分析单个文件夹，并获取 Top-K 检索文档内容"""
    score_file = os.path.join(folder_path, 'score.json')
    output_file = os.path.join(folder_path, f'hard_queries_top{top_k}.json')

    if not os.path.exists(score_file):
        print(f"  [Skip] No score.json found in {folder_path}")
        return None

    # 1. 加载分数
    with open(score_file, 'r') as f:
        scores_data = json.load(f)

    # 2. 加载真值和文档库
    print(f"  Processing {task_name} (Long: {is_long_context})...")
    examples, gold_key, document_store = load_data(task_name, cache_dir, is_long_context)
    
    if examples is None:
        return None

    hard_queries = []
    total_queries = 0

    for example in examples:
        q_id = example['id']
        if q_id not in scores_data:
            continue
            
        total_queries += 1
        q_scores = scores_data[q_id]
        gold_ids = example[gold_key]

        # 排序文档
        # sorted_docs 格式: [(doc_id, score), ...]
        sorted_docs = sorted(q_scores.items(), key=lambda x: x[1], reverse=True)
        ranked_doc_ids = [doc_id for doc_id, _ in sorted_docs]

        # 检查是否困难
        found_ranks = []
        is_hard = True
        
        for gid in gold_ids:
            if gid in ranked_doc_ids:
                rank = ranked_doc_ids.index(gid) + 1
                found_ranks.append(rank)
                if rank <= top_k:
                    is_hard = False
            else:
                found_ranks.append(-1)

        if is_hard:
            # 获取 Top-3 检索结果的 ID 和分数
            top_retrieved_summary = [[x[0], x[1]] for x in sorted_docs[:3]]
            
            # 查找并保存 Top-3 文档的文本内容
            top_retrieved_docs = []
            for doc_id, score in top_retrieved_summary:
                # 从 document_store 获取内容，默认值为提示信息
                content = document_store.get(doc_id, "[CONTENT NOT FOUND IN CORPUS]")
                top_retrieved_docs.append({
                    'id': doc_id,
                    'score': score,
                    'content': content  # 这里保存为 content 以保持一致
                })
            
            hard_queries.append({
                'id': q_id,
                'query': example['query'],
                'gold_ids': gold_ids,
                'found_ranks': found_ranks,
                'top_retrieved_summary': top_retrieved_summary,
                'top_retrieved_docs': top_retrieved_docs 
            })

    # 保存单个文件夹的详细报告
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(hard_queries, f, indent=2, ensure_ascii=False)

    return {
        'task': task_name,
        'long_context': is_long_context,
        'total': total_queries,
        'hard_count': len(hard_queries),
        'failure_rate': (len(hard_queries) / total_queries * 100) if total_queries > 0 else 0.0
    }

def main():
    parser = argparse.ArgumentParser(description="Batch analyze hard queries from a results root directory.")
    parser.add_argument('--results_root', type=str, required=True, 
                        help='Root directory containing task subfolders (e.g., results_bge)')
    parser.add_argument('--top_k', type=int, default=10, 
                        help='Threshold for hard query definition (default: 10)')
    parser.add_argument('--cache_dir', type=str, default='cache', help='HF dataset cache dir')

    args = parser.parse_args()

    if not os.path.exists(args.results_root):
        print(f"Error: Directory {args.results_root} does not exist.")
        exit(1)

    all_stats = []
    subdirs = sorted(os.listdir(args.results_root))
    
    print(f"Found {len(subdirs)} entries in {args.results_root}. Starting batch analysis...")
    print("-" * 60)

    for folder_name in subdirs:
        folder_path = os.path.join(args.results_root, folder_name)
        if not os.path.isdir(folder_path):
            continue

        # --- 自动解析 Task 和 Long Context ---
        # 假设文件夹命名格式包含: long_True 或 long_False
        is_long = 'long_True' in folder_name
        
        matched_task = None
        for task in VALID_TASKS:
            if folder_name.startswith(task):
                # 确保匹配的是完整的 task 名，防止前缀匹配错误 (如 bio 匹配 biology)
                if len(folder_name) > len(task) and folder_name[len(task)] == '_':
                    matched_task = task
                    break
        
        if not matched_task:
            print(f"  [Skip] Could not identify task from folder name: {folder_name}")
            continue

        # 执行分析
        stats = analyze_single_folder(folder_path, matched_task, is_long, args.top_k, args.cache_dir)
        if stats:
            all_stats.append(stats)

    # --- 输出汇总报告 ---
    print("\n" + "=" * 65)
    print(f"{'Task':<25} | {'Long':<5} | {'Total':<6} | {'Hard':<6} | {'Fail Rate':<8}")
    print("-" * 65)
    
    # 保存汇总 JSON
    summary_path = os.path.join(args.results_root, f'batch_summary_top{args.top_k}.json')
    
    for stat in all_stats:
        print(f"{stat['task']:<25} | {str(stat['long_context']):<5} | {stat['total']:<6} | {stat['hard_count']:<6} | {stat['failure_rate']:.2f}%")
    
    with open(summary_path, 'w') as f:
        json.dump(all_stats, f, indent=2)
    
    print("=" * 65)
    print(f"Batch analysis complete. Summary saved to: {summary_path}")
    print(f"Individual hard case files saved in each subfolder.")

if __name__ == '__main__':
    main()