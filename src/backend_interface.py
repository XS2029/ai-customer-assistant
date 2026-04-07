# src/backend_interface.py

from abc import ABC, abstractmethod
import os
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek

load_dotenv()

class InferenceBackend(ABC):
    @abstractmethod
    def generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        pass

class VLLMBackend(InferenceBackend):
    def __init__(self, model_path: str):
        from model_loader import Qwen2Model
        self.model = Qwen2Model(model_path)
    
    def generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        return self.model.generate(prompt, max_new_tokens, temperature, return_timing=False)

class MockMindieBackend(InferenceBackend):
    def generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        return "【模拟MindIE推理】您好，这是由国产化算力生成的回复。您的问题是：" + prompt[:50]

class TransformersBackend(InferenceBackend):
    def __init__(self, model_path: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype=torch.float32
        )
        self.device = self.model.device
    
    def generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True if temperature > 0 else False,
                pad_token_id=self.tokenizer.eos_token_id
            )
        input_len = inputs["input_ids"].shape[1]
        response_ids = outputs[0][input_len:]
        return self.tokenizer.decode(response_ids, skip_special_tokens=True)

class DeepSeekBackend(InferenceBackend):
    def __init__(self, model_name: str = "deepseek-chat", api_key: str = None, base_url: str = "https://api.deepseek.com/v1"):
        self.llm = ChatDeepSeek(
            model=model_name,
            api_key=api_key or os.getenv("DEEPSEEK_API_KEY"),
            base_url=base_url,
            temperature=0.7,
            max_tokens=512
        )
    
    def generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        # 注意：ChatDeepSeek 的 invoke 返回 AIMessage，需要提取 content
        response = self.llm.invoke(prompt, temperature=temperature, max_tokens=max_new_tokens)
        return response.content