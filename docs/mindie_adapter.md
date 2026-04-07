# 昇腾 NPU 适配方案：对接 MindIE 推理后端

## 1. 背景

当前项目已完成推理后端抽象层（`InferenceBackend` 基类），支持 `VLLMBackend`、`DeepSeekBackend`、`MockMindieBackend`、`TransformersBackend`。为满足国产化算力适配要求，需增加对**华为昇腾 NPU** 的支持，通过 MindIE 推理引擎替换原有后端。

## 2. 整体架构
┌─────────────────────────────────────────────────────┐
│ API 服务 (FastAPI) │
└─────────────────────────┬───────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────┐
│ InferenceBackend (抽象基类) │
│ + generate(prompt) │
└───────┬─────────────────┬─────────────────┬─────────┘
│ │ │
▼ ▼ ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────────┐
│ VLLMBackend │ │ DeepSeekAPI │ │ TransformersBackend│
└──────────────┘ └──────────────┘ └──────────────────┘
│
▼
┌──────────────────────────────────────────────────────┐
│ MindIEBackend (新增) │
│ - 通过 MindIE REST API 调用昇腾 NPU 推理服务 │
│ - 或直接加载 MindIE Python 库进行本地推理 │
└──────────────────────────────────────────────────────┘


## 3. MindIE 推理服务简介

MindIE 是华为昇腾提供的推理引擎套件，支持：
- 模型转换（`.onnx` / `.mindir` → 昇腾离线模型）
- 高性能推理服务（支持 gRPC / REST API）
- 多卡并行、动态 batch、量化推理

官方文档：https://www.hiascend.com/zh/software/mindie

## 4. 对接方案

### 4.1 方案一：通过 MindIE REST API 调用（推荐）

MindIE 提供标准的 HTTP API，部署命令示例：

```bash
# 启动 MindIE 服务（在昇腾服务器上）
mindie-service --model_path /path/to/qwen2-1.5b.mindir \
               --port 8080 \
               --max_batch_size 16
服务启动后，可通过 POST /v1/chat/completions 接口调用。

伪代码实现 MindIEBackend
python
# src/backend_interface.py 新增

import requests
from typing import Optional

class MindIEBackend(InferenceBackend):
    """昇腾 NPU 推理后端（通过 MindIE REST API）"""
    
    def __init__(self, api_url: str = "http://localhost:8080", model_name: str = "qwen"):
        self.api_url = api_url.rstrip('/')
        self.model_name = model_name
    
    def generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "stream": False
        }
        try:
            resp = requests.post(f"{self.api_url}/v1/chat/completions", json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            return f"[MindIE 错误] {str(e)}"
4.2 方案二：直接使用 MindIE Python 库（本地推理）
若需要在应用进程中直接调用昇腾 NPU，可使用 mindie Python 包（需安装）。

python
# 伪代码（需安装 mindie 包）
from mindie import MindIE

class MindIELocalBackend(InferenceBackend):
    def __init__(self, model_path: str):
        self.model = MindIE(model_path, device="npu:0")
    
    def generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        output = self.model.generate(prompt, max_length=max_new_tokens, temperature=temperature)
        return output
5. 集成到现有项目
5.1 修改 config.py
python
# 增加 MindIE 相关配置
BACKEND_TYPE = "mindie"   # 可选: vllm, deepseek, mock_mindie, transformers, mindie
MINDIE_API_URL = "http://192.168.1.100:8080"   # 昇腾服务器的 MindIE 服务地址
MINDIE_MODEL_NAME = "qwen2-1.5b"
5.2 修改 backend_interface.py 工厂逻辑
在根据 BACKEND_TYPE 创建后端实例时，增加 mindie 分支：

python
# 在 get_backend() 或 api.py 的初始化部分
if config.BACKEND_TYPE == "mindie":
    from src.backend_interface import MindIEBackend
    backend = MindIEBackend(api_url=config.MINDIE_API_URL, model_name=config.MINDIE_MODEL_NAME)
5.3 配置切换
无需修改任何业务代码（/chat, /chat_rag, /agent），只需修改 config.py 中的 BACKEND_TYPE，即可无缝切换到昇腾 NPU 推理。

6. 测试验证方法
在昇腾开发环境中，可以按以下步骤验证：

将 Qwen2-1.5B 模型转换为 MindIR 格式（使用昇腾工具链）。

启动 MindIE 服务并指定模型路径。

设置 BACKEND_TYPE = "mindie" 和正确的 MINDIE_API_URL。

运行 python src/run_api.py，调用 /chat 接口测试。

预期结果：请求正常返回，且监控日志显示推理耗时（与 GPU 版本相当或更优）。

7. 注意事项
本方案基于 MindIE 公开文档设计，未在实际昇腾环境中验证。

实际部署时需确认 MindIE 版本与模型格式兼容。

若需支持动态 batch 或流式输出，可参考 MindIE 的 gRPC 接口进一步扩展。

建议在生产环境使用容器化部署（MindIE Docker 镜像）简化依赖。

8. 扩展能力
支持多卡并行：通过 MindIE 的 --npu_ids 参数指定多张 NPU。

支持模型量化：MindIE 支持 INT8/INT4 量化，可降低显存占用。

支持 Prefix Caching：对于重复 prompt 场景，可开启 KV Cache 复用。