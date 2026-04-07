# src/app_gradio.py

import gradio as gr
import requests
import time
import concurrent.futures
from typing import Dict, List, Tuple

API_BASE = "http://localhost:8000"

def get_system_stats() -> Dict:
    """从 /monitor/queue 端点获取系统性能统计"""
    try:
        resp = requests.get(f"{API_BASE}/monitor/queue", timeout=3)
        if resp.status_code == 200:
            return resp.json()
        else:
            return {"count": 0, "avg_total_time": 0, "success_rate": 0, "recent_records": []}
    except Exception as e:
        print(f"获取监控统计失败: {e}")
        return {"count": 0, "avg_total_time": 0, "success_rate": 0, "recent_records": []}

def format_avg_latency() -> str:
    stats = get_system_stats()
    avg = stats.get("avg_total_time", 0)
    return f"{avg:.2f}秒" if avg else "暂无数据"

def chat_with_rag_or_plain(
    message: str,
    use_rag: bool = True,
    system_prompt: str = "",
    max_tokens: int = 300,
    temperature: float = 0.7
) -> Tuple[str, str, str, str]:
    """
    统一调用接口：
        - use_rag=True: 调用 /chat_rag (RAG增强)
        - use_rag=False: 调用 /chat (普通对话)
    返回: (回答文本, 引用来源文本, 本次耗时, 系统平均延迟)
    """
    if not message.strip():
        return "请输入问题。", "无", "0.00秒", "0.00秒"

    # 如果提供了系统提示词，将其与用户问题拼接
    if system_prompt.strip():
        final_prompt = f"{system_prompt.strip()}\n\n用户问题：{message}"
    else:
        final_prompt = message

    start_time = time.time()
    try:
        payload = {
            "prompt": final_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        endpoint = "/chat_rag" if use_rag else "/chat"
        resp = requests.post(f"{API_BASE}{endpoint}", json=payload, timeout=60)
        elapsed = time.time() - start_time

        if resp.status_code == 200:
            data = resp.json()
            answer = data.get("response", "无回答")
            # 处理引用来源
            if use_rag:
                sources = data.get("sources", [])
                sources_text = "\n\n".join([f"📄 来源 {i+1}:\n{src[:200]}{'...' if len(src)>200 else ''}"
                                            for i, src in enumerate(sources)]) if sources else "无引用文档"
            else:
                sources_text = "（RAG 未启用，无检索文档）"
            avg_latency = format_avg_latency()
            return answer, sources_text, f"{elapsed:.2f}秒", avg_latency
        else:
            error_msg = f"后端错误 (状态码 {resp.status_code}): {resp.text}"
            return error_msg, "无", f"{elapsed:.2f}秒", "获取失败"
    except Exception as e:
        elapsed = time.time() - start_time
        return f"请求异常: {str(e)}", "无", f"{elapsed:.2f}秒", "获取失败"

def run_concurrent_test(num_requests: int = 10, question: str = "宽带红灯怎么办") -> str:
    """并发测试（固定使用 RAG 接口）"""
    def send_one(q):
        start = time.time()
        try:
            resp = requests.post(f"{API_BASE}/chat_rag", json={"prompt": q, "max_tokens": 100, "temperature": 0.7}, timeout=60)
            elapsed = time.time() - start
            return elapsed if resp.status_code == 200 else None
        except Exception:
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_requests) as executor:
        futures = [executor.submit(send_one, question) for _ in range(num_requests)]
        results = []
        for f in concurrent.futures.as_completed(futures):
            try:
                res = f.result()
                if res is not None:
                    results.append(res)
            except Exception:
                pass

    if not results:
        return f"❌ 所有请求均失败，请检查后端服务是否正常。"

    avg_delay = sum(results) / len(results)
    success_rate = len(results) / num_requests * 100
    return f"✅ 完成 {len(results)}/{num_requests} 个请求 (成功率 {success_rate:.1f}%)\n平均延迟: {avg_delay:.2f} 秒"

# ========== Gradio 界面 ==========
with gr.Blocks(title="智能客服助手", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📞 中国移动智能客服助手")
    gr.Markdown("基于 RAG 和智能体技术，可回答套餐、宽带故障等问题。")

    with gr.Row():
        # 左侧：聊天区域
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(label="对话记录", height=500)
            msg = gr.Textbox(label="输入您的问题", placeholder="例如：宽带红灯怎么办？", lines=2)
            with gr.Row():
                clear = gr.Button("🗑️ 清空对话", variant="secondary")
                # 可添加其他按钮（如导出对话），此处省略

        # 右侧：侧边栏设置区
        with gr.Column(scale=1):
            # ---------- 1. 功能开关区 ----------
            with gr.Group():
                gr.Markdown("### ⚙️ 功能设置")
                rag_switch = gr.Checkbox(label="🔍 启用 RAG（知识库检索）", value=True)
                show_sources_switch = gr.Checkbox(label="📄 显示引用文档", value=True)
                system_prompt_box = gr.Textbox(
                    label="🧠 系统提示词（可选）",
                    placeholder="例如：你是一个专业的运营商客服，回答要简洁专业。",
                    lines=3,
                    interactive=True
                )

            # ---------- 2. 性能指标区 ----------
            with gr.Group():
                gr.Markdown("### 📊 性能指标")
                avg_latency_display = gr.Textbox(label="系统平均延迟", value="加载中...", interactive=False)
                refresh_btn = gr.Button("🔄 刷新系统指标", size="sm")
                gr.Markdown("---")
                gr.Markdown("### ⏱️ 本次请求耗时")
                current_latency = gr.Textbox(label="请求耗时", value="--", interactive=False)

            # ---------- 3. 引用文档显示区（可折叠） ----------
            with gr.Group(visible=True) as sources_group:
                gr.Markdown("### 📚 当前回答引用文档")
                sources_display = gr.Textbox(label="引用来源", value="暂无", lines=8, interactive=False)

            # ---------- 4. 压力测试区 ----------
            with gr.Group():
                gr.Markdown("### 🧪 压力测试")
                concurrent_btn = gr.Button("🚀 模拟10路并发 (问题: 宽带红灯怎么办)")
                concurrency_output = gr.Textbox(label="并发测试结果", value="尚未测试", lines=3, interactive=False)

    # ========== 交互逻辑 ==========
    def respond(message, chat_history, use_rag, show_sources, system_prompt):
        """处理用户消息，返回更新后的组件"""
        if not message.strip():
            return "", chat_history, "无", "--", "加载中..."

        # 调用核心函数
        answer, sources, req_latency, sys_avg = chat_with_rag_or_plain(
            message=message,
            use_rag=use_rag,
            system_prompt=system_prompt,
            max_tokens=300,
            temperature=0.7
        )

        # 更新聊天记录（使用字典列表格式）
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": answer})

        # 根据“显示引用文档”开关决定是否显示来源
        if show_sources:
            sources_text = sources
        else:
            sources_text = "（引用文档已隐藏）"

        # 返回：清空输入框，更新聊天记录，更新引用文档显示，更新本次耗时，更新系统平均延迟
        return "", chat_history, sources_text, req_latency, sys_avg

    def refresh_latency():
        return format_avg_latency()

    def clear_chat():
        return [], "（引用文档已隐藏）" if not show_sources_switch.value else "暂无", "--", "加载中..."

    # 注意：clear_chat 需要知道 show_sources_switch 的当前值，但 Gradio 事件不能直接访问其他组件的值
    # 解决方案：在 clear 回调中读取 show_sources_switch 的值作为参数
    def clear_with_switch(show_sources):
        default_sources = "暂无" if show_sources else "（引用文档已隐藏）"
        return [], default_sources, "--", "加载中..."

    def run_test():
        return run_concurrent_test(10, "宽带红灯怎么办")

    # 绑定事件
    msg.submit(
        respond,
        [msg, chatbot, rag_switch, show_sources_switch, system_prompt_box],
        [msg, chatbot, sources_display, current_latency, avg_latency_display]
    )
    clear.click(
        lambda show_sources: clear_with_switch(show_sources),
        inputs=[show_sources_switch],
        outputs=[chatbot, sources_display, current_latency, avg_latency_display]
    )
    refresh_btn.click(refresh_latency, None, avg_latency_display)
    concurrent_btn.click(run_test, None, concurrency_output)

    # 当显示引用文档开关变化时，更新 sources_display 的内容（保持与当前对话一致）
    # 为了简单，我们不在开关变化时自动刷新历史记录，只影响后续回答。也可以添加一个刷新按钮。
    # 高级优化：点击开关时重新显示最近一次回答的来源（需要存储上一次回答的来源，此处略）

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)