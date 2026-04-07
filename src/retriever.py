# src/retriever.py

import os
from typing import List
from langchain_core.documents import Document  # 新版本路径
# 兼容旧版本：如果上面失败，可以尝试备用导入，但 langchain_core 通常已安装
try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
except ImportError:
    from langchain.embeddings import HuggingFaceEmbeddings

try:
    from langchain_community.vectorstores import Chroma
except ImportError:
    from langchain.vectorstores import Chroma

import config

# 全局变量：懒加载向量数据库
_vectorstore = None
CHROMA_DB_DIR = "./chroma_db"

def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        _vectorstore = Chroma(
            persist_directory=CHROMA_DB_DIR,
            embedding_function=embedding_model,
            collection_name="operator_knowledge"
        )
        print(f"向量数据库加载成功，包含 {_vectorstore._collection.count()} 个文本块")
    return _vectorstore

def query_knowledge(query: str, k: int = 3) -> List[Document]:
    """
    根据用户问题检索知识库，返回最相关的 k 个文档片段
    """
    vectorstore = _get_vectorstore()
    docs = vectorstore.similarity_search(query, k=k)
    return docs

if __name__ == "__main__":
    test_query = "宽带红灯"
    print(f"测试检索：'{test_query}'")
    results = query_knowledge(test_query, k=2)
    print(f"找到 {len(results)} 个相关片段：\n")
    for i, doc in enumerate(results):
        print(f"--- 结果 {i+1} (来源: {doc.metadata.get('source', 'unknown')}) ---")
        print(doc.page_content)
        print()