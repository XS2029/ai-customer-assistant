# src/build_vectordb.py

import os
import sys
import glob
import shutil

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ========== 兼容性导入 ==========
try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
except ImportError:
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain.embeddings import HuggingFaceEmbeddings

try:
    from langchain_community.vectorstores import Chroma
except ImportError:
    from langchain.vectorstores import Chroma

# ========== 配置参数（调优后的最佳值） ==========
DATA_DIR = "./data"                # 原始知识库目录
CHROMA_DB_DIR = "./chroma_db"      # 向量数据库持久化目录

# 文本分割参数（调优结果：chunk_size=200, chunk_overlap=20）
CHUNK_SIZE = 200
CHUNK_OVERLAP = 20

# 嵌入模型（保持与检索时一致）
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def main():
    # 1. 初始化分割器
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    
    # 2. 初始化嵌入模型
    print("正在加载嵌入模型...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'}
    )
    
    # 3. 读取所有 .txt 文件
    documents = []
    txt_files = glob.glob(os.path.join(DATA_DIR, "*.txt"))
    print(f"找到 {len(txt_files)} 个文件: {txt_files}")
    
    for file_path in txt_files:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        source = os.path.basename(file_path).replace(".txt", "")
        doc = Document(page_content=content, metadata={"source": source})
        documents.append(doc)
    
    # 4. 切分文档
    chunks = text_splitter.split_documents(documents)
    print(f"切分后共有 {len(chunks)} 个文本块")
    
    # 5. 如果已有数据库则删除（重新构建）
    if os.path.exists(CHROMA_DB_DIR):
        shutil.rmtree(CHROMA_DB_DIR)
        print(f"已删除旧数据库 {CHROMA_DB_DIR}")
    
    # 6. 创建向量数据库（Chroma 0.4.x 自动持久化，无需显式调用 .persist()）
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_DB_DIR,
        collection_name="operator_knowledge"
    )
    print(f"向量数据库已保存到 {CHROMA_DB_DIR}")
    
    # 7. 快速测试检索
    print("\n=== 测试检索 ===")
    test_query = "宽带红灯怎么办"
    results = vectorstore.similarity_search(test_query, k=3)
    print(f"查询: {test_query}")
    for i, doc in enumerate(results):
        print(f"结果 {i+1} (来源: {doc.metadata['source']})")
        print(doc.page_content[:150] + "...\n")

if __name__ == "__main__":
    main()