# src/test_retrieval.py

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_DB_DIR = "./chroma_db"
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

# 关键修改：指定 collection_name 与 build_vectordb.py 中一致
vectorstore = Chroma(
    persist_directory=CHROMA_DB_DIR,
    embedding_function=embedding_model,
    collection_name="operator_knowledge"   # 添加这一行
)

while True:
    query = input("请输入问题（或按 q 退出）: ")
    if query.lower() == 'q':
        break
    docs = vectorstore.similarity_search(query, k=2)
    print("检索结果：")
    if not docs:
        print("（未找到相关结果，请检查知识库内容）")
    for i, doc in enumerate(docs):
        print(f"{i+1}. [{doc.metadata['source']}] {doc.page_content}")
    print()