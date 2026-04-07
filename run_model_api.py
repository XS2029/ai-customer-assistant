# run_model_api.py
# 这是一个独立的脚本，用于启动与 OpenAI API 兼容的模型服务
# 请将它放在你的项目根目录 (E:\PythonProject\ai_customer_assistant) 下

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import uvicorn
from typing import List, Optional, Dict, Any

# 1. 加载模型 (使用你已经下载好的本地模型)
print("Loading model...")
model_path = "./models/qwen2-1.5b-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    device_map="auto", # 自动选择设备
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
print("Model loaded successfully.")

# 2. 定义 API 服务
app = FastAPI(title="Qwen Model API")

# 定义请求体结构，符合 OpenAI Chat Completions 格式
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = "qwen2-1.5b-instruct"
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 200
    temperature: Optional[float] = 0.7
    stream: Optional[bool] = False

@app.post("/v1/chat/completions")
async def create_chat_completion(request: ChatCompletionRequest):
    try:
        # 将消息列表转换为模型提示词
        # 这里简单拼接，复杂场景可使用 tokenizer.apply_chat_template
        prompt = ""
        for msg in request.messages:
            if msg.role == "user":
                prompt += f"<|im_start|>user\n{msg.content}<|im_end|>\n"
            elif msg.role == "assistant":
                prompt += f"<|im_start|>assistant\n{msg.content}<|im_end|>\n"
            elif msg.role == "system":
                prompt += f"<|im_start|>system\n{msg.content}<|im_end|>\n"
        prompt += "<|im_start|>assistant\n"

        # 模型生成
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                do_sample=True if request.temperature > 0 else False,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # 解码响应
        input_length = inputs["input_ids"].shape[1]
        response_ids = outputs[0][input_length:]
        response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
        
        # 构造符合 OpenAI 格式的响应
        return {
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "created": 1234567890,
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": response_text},
                    "finish_reason": "stop"
                }
            ],
            "usage": {"prompt_tokens": len(inputs["input_ids"][0]), "completion_tokens": len(response_ids), "total_tokens": 0}
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)