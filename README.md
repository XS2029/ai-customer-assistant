根据你的要求，我将编写一份简洁、真实的 README.md，不添加虚假截图，只描述现有功能。

```markdown
# 智能客服助手 —— 运营商场景 AI 应用原型

基于 RAG 和智能体技术构建的可交互客服系统，支持知识库检索、工具调用、性能监控与国产化适配架构。

## 功能特性

- **RAG 增强对话**：检索本地知识库（宽带故障、套餐说明）并生成带引用的回答
- **智能体（Agent）**：自动选择工具（知识库检索、排队人数模拟），展示推理过程
- **可插拔后端**：支持 DeepSeek API、MockMindIE、Transformers 等后端，一行配置切换
- **性能监控**：记录请求延迟、成功率，提供实时仪表板图片
- **Web 对话界面**：Gradio 实现，支持 RAG 开关、系统提示词自定义

## 技术栈

| 组件 | 技术 |
|------|------|
| Web 框架 | FastAPI + Uvicorn |
| 对话界面 | Gradio |
| 向量数据库 | Chroma |
| 嵌入模型 | sentence-transformers/all-MiniLM-L6-v2 |
| 大模型推理 | DeepSeek API（可切换至 MockMindIE / Transformers） |
| 智能体框架 | LangChain (ReAct) |
| 监控 | 自定义装饰器 + pynvml（GPU 监控） |

## 环境要求

- Python 3.12
- 操作系统：Windows / Linux
- （可选）NVIDIA GPU 用于本地模型测试

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/yourname/ai_customer_assistant.git
cd ai_customer_assistant
```

### 2. 创建虚拟环境并安装依赖

```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Linux

pip install -r requirements.txt
```

### 3. 配置 DeepSeek API（必须）

在项目根目录创建 `.env` 文件：

```
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
```

### 4. 准备知识库文档

将业务文档（`.txt` 格式）放入 `data/` 目录，示例已包含宽带故障和套餐说明。

### 5. 构建向量数据库

```bash
python src/build_vectordb.py
```

### 6. 启动 API 服务

```bash
python src/run_api.py
```

服务默认运行在 `http://localhost:8000`。

### 7. 启动 Web 对话界面（新终端）

```bash
python src/app_gradio.py
```

浏览器打开 `http://127.0.0.1:7860` 即可使用。

### 8. （可选）启动性能仪表板

```bash
python src/dashboard.py
```

每 5 秒更新 `logs/dashboard.png` 图片，展示请求延迟和 GPU 显存。

## API 接口示例

### 普通对话

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "你好", "max_tokens": 100}'
```

### RAG 增强对话

```bash
curl -X POST http://localhost:8000/chat_rag \
  -H "Content-Type: application/json" \
  -d '{"prompt": "宽带红灯怎么办"}'
```

返回示例：

```json
{
  "response": "如果光猫亮红灯，表示光纤信号丢失...",
  "sources": ["宽带故障排查指南：..."],
  "elapsed_time": 8.23,
  "prompt_len": 7,
  "output_len": 45
}
```

### 智能体接口

```bash
curl -X POST http://localhost:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"prompt": "上海移动营业厅排队人数"}'
```

返回包含 `intermediate_steps` 推理过程。

## 架构设计

```
┌─────────────────────────────────────────────────────────┐
│                    Gradio Web 界面                        │
└───────────────────────────┬─────────────────────────────┘
                            │ HTTP
┌───────────────────────────▼─────────────────────────────┐
│              FastAPI 服务 (api.py)                       │
│  /chat  /chat_rag  /agent  /monitor/queue               │
└───────────┬─────────────────────────────┬───────────────┘
            │                             │
            ▼                             ▼
┌───────────────────────┐    ┌───────────────────────────┐
│   推理后端适配层        │    │       监控模块             │
│  (backend_interface)  │    │  (monitor.py + dashboard) │
│  - DeepSeekBackend    │    │  - 请求队列                │
│  - MockMindieBackend  │    │  - GPU 采样                │
│  - TransformersBackend│    │  - 日志文件                │
└───────────┬───────────┘    └───────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────┐
│                  RAG / 智能体模块                         │
│  - retriever.py (Chroma 向量检索)                        │
│  - agent.py (LangChain ReAct Agent)                     │
└─────────────────────────────────────────────────────────┘
```

## 国产化适配亮点

- **抽象后端接口**：`InferenceBackend` 基类统一 `generate()` 方法，新增后端仅需实现该类。
- **MindIE 适配方案**：已设计 `MindIEBackend` 伪代码，可通过 REST API 对接华为昇腾 NPU，详见 `docs/mindie_adapter.md`。
- **配置驱动**：修改 `config.py` 中的 `BACKEND_TYPE` 即可在 DeepSeek / MockMindie / Transformers 间切换，业务代码零修改。

## 监控与运维

- 每次请求自动记录到内存队列（最近 100 条），可通过 `/monitor/queue` 获取统计摘要。
- GPU 监控脚本 `gpu_monitor.py` 每 10 秒采样显存、温度，写入 CSV。
- 仪表板脚本 `dashboard.py` 生成可视化图片，展示延迟趋势和资源占用。

## 项目结构

```
.
├── config.py                # 配置（后端类型、路径）
├── .env                     # API Key（不提交）
├── requirements.txt
├── data/                    # 知识库 txt 文件
├── chroma_db/               # 向量数据库（自动生成）
├── logs/                    # 日志、监控图片、性能报告
├── src/
│   ├── api.py               # FastAPI 主服务
│   ├── app_gradio.py        # Web 对话界面
│   ├── agent.py             # 智能体实现
│   ├── backend_interface.py # 推理后端抽象 + 各后端实现
│   ├── retriever.py         # 知识检索
│   ├── build_vectordb.py    # 构建向量库
│   ├── monitor.py           # 请求监控
│   ├── dashboard.py         # 仪表板图片生成
│   ├── gpu_monitor.py       # GPU 采样脚本
│   └── run_api.py           # 启动入口
├── test/                    # 测试脚本
└── docs/                    # 文档（国产化适配方案等）
```

## 已知限制

- 实际推理使用 DeepSeek API，本地未部署 vLLM 或昇腾 NPU。
- GPU 监控在无 NVIDIA 显卡时不可用（脚本会优雅降级）。
- 智能体的工具调用依赖大模型能力，DeepSeek 支持良好；若使用小模型可能效果下降。

## 后续优化方向

- 接入更高效的本地推理引擎（vLLM / llama.cpp）
- 增加流式响应支持
- 使用 LangGraph 构建更复杂的多步智能体
- 容器化部署（Docker + 昇腾基础镜像）