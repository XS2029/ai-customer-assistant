# test/test_retrieval_tuning.py

import sys
import os
import json
import shutil
import time
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ========== 兼容性导入（优先使用新版） ==========
try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

# 优先使用 langchain_huggingface（新版）
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    except ImportError:
        from langchain.embeddings import HuggingFaceEmbeddings

try:
    from langchain_community.vectorstores import Chroma
except ImportError:
    from langchain.vectorstores import Chroma

import glob

DATA_DIR = "./data"

# 根据你实际的知识库内容调整期望关键词
# 注意：你的 data/broadband.txt 和 data/package.txt 中的具体内容
TEST_QUERIES = [
    {"query": "宽带红灯怎么办", "expected_keywords": ["红灯", "光纤", "信号", "光猫"]},
    {"query": "129元套餐包含什么", "expected_keywords": ["40GB", "800分钟", "200M", "129"]},
    {"query": "忘记宽带密码", "expected_keywords": ["APP", "10086", "重置", "密码"]},
]

CONFIGURATIONS = [
    {"name": "small_chunk", "chunk_size": 100, "chunk_overlap": 10, "k": 3},
    {"name": "medium_chunk", "chunk_size": 200, "chunk_overlap": 20, "k": 3},
    {"name": "large_chunk", "chunk_size": 400, "chunk_overlap": 40, "k": 3},
    {"name": "more_retrieval", "chunk_size": 200, "chunk_overlap": 20, "k": 5},
    {"name": "more_overlap", "chunk_size": 200, "chunk_overlap": 40, "k": 3},
]

def build_vectorstore(chunk_size: int, chunk_overlap: int, persist_dir: str):
    """用指定参数构建向量数据库"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    documents = []
    txt_files = glob.glob(os.path.join(DATA_DIR, "*.txt"))
    for file_path in txt_files:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        source = os.path.basename(file_path).replace(".txt", "")
        doc = Document(page_content=content, metadata={"source": source})
        documents.append(doc)
    
    chunks = text_splitter.split_documents(documents)
    print(f"切分后共 {len(chunks)} 个文本块")
    
    # 如果目录已存在，先删除（注意：需要确保没有其他进程占用）
    if os.path.exists(persist_dir):
        # 尝试删除，如果失败则等待后重试
        for _ in range(3):
            try:
                shutil.rmtree(persist_dir)
                break
            except PermissionError:
                print(f"目录 {persist_dir} 被占用，等待 1 秒后重试...")
                time.sleep(1)
        else:
            print(f"警告：无法删除 {persist_dir}，将使用新目录名")
            persist_dir = persist_dir + "_new"
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_dir,
        collection_name="test_collection"
    )
    # Chroma 0.4.x 自动持久化，不需要显式调用 persist()
    # 但为了兼容旧版，保留也无妨
    try:
        vectorstore.persist()
    except Exception:
        pass
    return vectorstore

def evaluate_retrieval(vectorstore, top_k: int):
    """评估检索质量"""
    results = []
    for test in TEST_QUERIES:
        docs = vectorstore.similarity_search(test["query"], k=top_k)
        retrieved_text = " ".join([doc.page_content for doc in docs])
        
        keyword_matches = 0
        for keyword in test["expected_keywords"]:
            if keyword in retrieved_text:
                keyword_matches += 1
        keyword_hit_rate = keyword_matches / len(test["expected_keywords"]) if test["expected_keywords"] else 0
        
        results.append({
            "query": test["query"],
            "expected_keywords": test["expected_keywords"],
            "retrieved_chunks": len(docs),
            "keyword_hit_rate": keyword_hit_rate,
            "retrieved_content": retrieved_text[:200]
        })
    
    return results

def safe_rmtree(path):
    """安全删除目录，处理权限错误"""
    if not os.path.exists(path):
        return
    for _ in range(3):
        try:
            shutil.rmtree(path)
            return
        except PermissionError:
            time.sleep(1)
    print(f"无法删除 {path}，请手动清理")

def run_tuning():
    all_results = []
    
    print("="*60)
    print("RAG 参数调优测试")
    print("="*60)
    
    for cfg in CONFIGURATIONS:
        print(f"\n测试配置: {cfg['name']}")
        print(f"  chunk_size={cfg['chunk_size']}, chunk_overlap={cfg['chunk_overlap']}, top_k={cfg['k']}")
        
        temp_db = f"./temp_chroma_{cfg['name']}"
        
        vectorstore = build_vectorstore(cfg["chunk_size"], cfg["chunk_overlap"], temp_db)
        eval_results = evaluate_retrieval(vectorstore, cfg["k"])
        
        avg_hit_rate = sum(r["keyword_hit_rate"] for r in eval_results) / len(eval_results)
        
        config_result = {
            "config_name": cfg["name"],
            "chunk_size": cfg["chunk_size"],
            "chunk_overlap": cfg["chunk_overlap"],
            "top_k": cfg["k"],
            "avg_keyword_hit_rate": avg_hit_rate,
            "detailed_results": eval_results
        }
        all_results.append(config_result)
        
        print(f"  平均关键词命中率: {avg_hit_rate:.2%}")
        
        # 关闭 Chroma 连接并删除临时目录
        del vectorstore
        safe_rmtree(temp_db)
    
    # 找出最佳配置
    best_config = max(all_results, key=lambda x: x["avg_keyword_hit_rate"])
    
    print("\n" + "="*60)
    print("调优结论")
    print("="*60)
    print(f"最佳配置: {best_config['config_name']}")
    print(f"  chunk_size={best_config['chunk_size']}, chunk_overlap={best_config['chunk_overlap']}, top_k={best_config['top_k']}")
    print(f"  平均关键词命中率: {best_config['avg_keyword_hit_rate']:.2%}")
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "configurations": all_results,
        "best_config": best_config,
        "recommendation": {
            "chunk_size": best_config["chunk_size"],
            "chunk_overlap": best_config["chunk_overlap"],
            "top_k": best_config["top_k"]
        }
    }
    
    os.makedirs("logs", exist_ok=True)
    with open("logs/retrieval_tuning_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print("\n调优报告已保存到 logs/retrieval_tuning_report.json")
    return best_config

if __name__ == "__main__":
    best = run_tuning()