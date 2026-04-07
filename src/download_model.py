# src/download_model.py

import os
import shutil
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen2-1.5B-Instruct"
save_dir = "./models/qwen2-1.5b-instruct"

# 使用镜像加速
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

print(f"正在加载模型 {model_name}（如果已缓存则直接使用）...")

try:
    # 加载模型（会自动从缓存或网络获取，不会重复下载已存在的文件）
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        device_map="cpu",
        torch_dtype="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    
    # 保存到本地文件夹
    print(f"正在保存模型到 {save_dir} ...")
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    
    print(f"✓ 模型保存成功！路径：{os.path.abspath(save_dir)}")
    
except Exception as e:
    print(f"✗ 操作失败：{e}")