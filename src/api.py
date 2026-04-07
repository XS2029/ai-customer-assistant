# src/api.py (最终正确版)

import logging
import time
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import config
from src.backend_interface import VLLMBackend, MockMindieBackend, TransformersBackend, DeepSeekBackend
from src.retriever import query_knowledge
from src.agent import run_agent_with_steps
from src.monitor import monitor_request, get_queue_summary

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/inference.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 根据配置选择后端
if config.BACKEND_TYPE == "vllm":
    logger.info("使用 VLLMBackend")
    backend = VLLMBackend(config.MODEL_PATH)
elif config.BACKEND_TYPE == "mock_mindie":
    logger.info("使用 MockMindieBackend")
    backend = MockMindieBackend()
elif config.BACKEND_TYPE == "transformers":
    logger.info("使用 TransformersBackend")
    backend = TransformersBackend(config.MODEL_PATH)
elif config.BACKEND_TYPE == "deepseek":
    logger.info("使用 DeepSeekBackend")
    backend = DeepSeekBackend(
        model_name=getattr(config, 'DEEPSEEK_MODEL', 'deepseek-chat'),
        base_url=getattr(config, 'DEEPSEEK_API_BASE', 'https://api.deepseek.com/v1')
    )
else:
    raise ValueError(f"未知的后端类型: {config.BACKEND_TYPE}")

app = FastAPI(title="智能客服助手 - 支持 Agent")

class ChatRequest(BaseModel):
    prompt: str
    max_tokens: int = 100
    temperature: float = 0.7

class ChatResponse(BaseModel):
    response: str
    elapsed_time: float
    prompt_len: int
    output_len: int
    backend: str

class RAGChatResponse(ChatResponse):
    sources: List[str]

class AgentRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7

class AgentStep(BaseModel):
    action: Dict[str, Any]
    observation: str

class AgentResponse(BaseModel):
    input: str
    output: str
    intermediate_steps: List[AgentStep]

@app.post("/chat", response_model=ChatResponse)
@monitor_request
async def chat(request: Request, chat_req: ChatRequest):
    start_time = time.time()
    try:
        prompt_len = len(chat_req.prompt)
        answer = backend.generate(
            prompt=chat_req.prompt,
            max_new_tokens=chat_req.max_tokens,
            temperature=chat_req.temperature
        )
        output_len = len(answer) // 2
        elapsed = time.time() - start_time
        logger.info(f"backend={config.BACKEND_TYPE}, prompt_len={prompt_len}, output_len={output_len}, total_time={elapsed:.3f}s")
        return ChatResponse(
            response=answer,
            elapsed_time=elapsed,
            prompt_len=prompt_len,
            output_len=output_len,
            backend=config.BACKEND_TYPE
        )
    except Exception as e:
        logger.error(f"推理失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat_rag", response_model=RAGChatResponse)
@monitor_request
async def chat_rag(request: Request, chat_req: ChatRequest):
    start_time = time.time()
    try:
        docs = query_knowledge(chat_req.prompt, k=3)
        contexts = [doc.page_content for doc in docs]
        sources = contexts.copy()
        if contexts:
            context_str = "\n\n".join(contexts)
            enhanced_prompt = f"基于以下信息回答问题：\n{context_str}\n\n问题：{chat_req.prompt}\n\n答案："
        else:
            enhanced_prompt = chat_req.prompt
            sources = ["（无相关文档）"]
        prompt_len = len(enhanced_prompt)
        answer = backend.generate(
            prompt=enhanced_prompt,
            max_new_tokens=chat_req.max_tokens,
            temperature=chat_req.temperature
        )
        output_len = len(answer) // 2
        elapsed = time.time() - start_time
        logger.info(f"[RAG] backend={config.BACKEND_TYPE}, prompt_len={prompt_len}, output_len={output_len}, total_time={elapsed:.3f}s")
        return RAGChatResponse(
            response=answer,
            elapsed_time=elapsed,
            prompt_len=prompt_len,
            output_len=output_len,
            backend=config.BACKEND_TYPE,
            sources=sources
        )
    except Exception as e:
        logger.error(f"RAG 推理失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/agent", response_model=AgentResponse)
@monitor_request
async def agent_endpoint(request: Request, agent_req: AgentRequest):
    try:
        logger.info(f"[Agent] 收到请求: {agent_req.prompt[:50]}...")
        result = run_agent_with_steps(agent_req.prompt)
        logger.info(f"[Agent] 完成，中间步骤数: {len(result['intermediate_steps'])}")
        formatted_steps = [
            AgentStep(action=step["action"], observation=step["observation"])
            for step in result["intermediate_steps"]
        ]
        return AgentResponse(
            input=result["input"],
            output=result["output"],
            intermediate_steps=formatted_steps
        )
    except Exception as e:
        logger.error(f"[Agent] 执行失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "alive", "backend": config.BACKEND_TYPE}

@app.get("/monitor/queue")
async def monitor_queue():
    """返回最近请求的统计摘要"""
    return get_queue_summary()