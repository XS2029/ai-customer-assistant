# src/model_server.py

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import time
import logging

# 1. 配置日志（方便调试和监控）
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 2. 加载模型和分词器（在服务启动时只加载一次）
MODEL_PATH = "./models/qwen2-1.5b-instruct"  # 你的模型路径

logger.info("正在加载模型，请稍等...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    device_map="auto",          # 自动选择 GPU（如果有）否则 CPU
    torch_dtype=torch.float16   # 半精度节省显存，如果 CPU 不支持可改为 torch.float32
)
logger.info("模型加载完成！")

# 3. 创建 FastAPI 应用
app = FastAPI(title="Qwen2 智能客服助手", description="一个简单的模型推理 API")

# 4. 定义请求和响应的数据结构
class ChatRequest(BaseModel):
    prompt: str                # 用户输入的消息
    max_tokens: int = 100      # 最多生成多少个新 token
    temperature: float = 0.7   # 随机性（0~1，越小越确定）

class ChatResponse(BaseModel):
    response: str              # 模型生成的回复
    elapsed_time: float        # 处理耗时（秒）

# 5. 编写 /chat 接口
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        start_time = time.time()
        
        # 将用户输入编码为模型输入
        inputs = tokenizer(request.prompt, return_tensors="pt").to(model.device)
        
        # 生成回复
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                do_sample=True if request.temperature > 0 else False,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # 解码输出（去掉输入部分）
        input_length = inputs["input_ids"].shape[1]
        response_ids = outputs[0][input_length:]
        response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
        
        elapsed = time.time() - start_time
        logger.info(f"处理完成，耗时 {elapsed:.2f} 秒")
        
        return ChatResponse(response=response_text, elapsed_time=elapsed)
    
    except Exception as e:
        logger.error(f"错误：{e}")
        raise HTTPException(status_code=500, detail=str(e))

# 6. 健康检查接口（方便监控）
@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": True}

# 在 model_server.py 末尾添加
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)