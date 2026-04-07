# src/model_loader.py

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

logger = logging.getLogger(__name__)

class Qwen2Model:
    """封装 Qwen2 模型的加载和推理"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.device = None
        self.tokenizer = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        logger.info(f"正在从 {self.model_path} 加载模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            device_map="auto",          # 自动选择 GPU/CPU
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True
        )
        self.device = self.model.device
        logger.info(f"模型加载完成，运行设备: {self.device}")
    
    # 在 class Qwen2Model 中，替换 generate 方法
    def generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7, return_timing: bool = False):
        """生成回复，可选择返回首 token 时间和总时间"""
        import time
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_length = inputs["input_ids"].shape[1]
    
        if not return_timing:
            # 原有快速模式
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True if temperature > 0 else False,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            response_ids = outputs[0][input_length:]
            response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
            return response_text
        else:
            # 逐 token 生成模式，用于测量 TTFT
            generated_ids = []
            current_input = inputs["input_ids"]
            ttft = None
            start_time = time.time()
            for step in range(max_new_tokens):
                with torch.no_grad():
                    outputs = self.model(current_input)
                    logits = outputs.logits[0, -1, :] / temperature
                    # 采样下一个 token
                    probs = torch.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                    generated_ids.append(next_token.item())
                    # 记录首 token 时间
                    if step == 0:
                        ttft = time.time() - start_time
                    # 拼接输入继续生成
                    current_input = torch.cat([current_input, next_token.unsqueeze(0)], dim=-1)
                    if next_token.item() == self.tokenizer.eos_token_id:
                        break
            total_time = time.time() - start_time
            response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            return response_text, ttft, total_time