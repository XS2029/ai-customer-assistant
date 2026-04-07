# src/agent.py

import sys
import os
import warnings
from typing import Dict, Any, List
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", category=UserWarning)

from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain.tools import tool
from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

import config
from src.retriever import query_knowledge

load_dotenv()

# ========== 工具定义 ==========
@tool
def query_knowledge_tool(query: str) -> str:
    """
    从运营商知识库中检索信息，包括宽带故障排查指南和5G套餐说明。
    当用户询问宽带问题、套餐内容、故障排除等问题时，使用此工具。
    """
    print(f"[Tool] 调用 query_knowledge_tool，查询: {query}")
    docs = query_knowledge(query, k=3)
    if not docs:
        return "未找到相关信息，请尝试其他问题。"
    result = "\n\n".join([f"[来源: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}" for doc in docs])
    print(f"[Tool] query_knowledge_tool 返回 {len(docs)} 个片段")
    return result

@tool
def get_queue_time(location: str = "上海") -> str:
    """
    模拟查询营业厅当前排队人数。当用户询问营业厅排队情况、等待时间等问题时使用。
    参数 location 是营业厅所在城市或区域，默认为上海。
    """
    print(f"[Tool] 调用 get_queue_time，地点: {location}")
    import hashlib
    hash_val = int(hashlib.md5(location.encode()).hexdigest()[:8], 16)
    queue_number = (hash_val % 30) + 5
    wait_time = queue_number * 2
    result = f"【模拟数据】{location}地区的营业厅当前排队人数约为 {queue_number} 人，预计等待时间约 {wait_time} 分钟。"
    print(f"[Tool] get_queue_time 返回: {result}")
    return result

# ========== 初始化 DeepSeek LLM ==========
print("正在初始化 DeepSeek Agent...")
llm = ChatDeepSeek(
    model=config.DEEPSEEK_MODEL if hasattr(config, 'DEEPSEEK_MODEL') else "deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=config.DEEPSEEK_API_BASE if hasattr(config, 'DEEPSEEK_API_BASE') else "https://api.deepseek.com/v1",
    temperature=0.7,
    max_tokens=512
)

tools = [query_knowledge_tool, get_queue_time]

# 创建提示模板（适用于 tool calling agent）
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个智能的运营商客服助手。你可以使用提供的工具来回答用户问题。"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# 创建 tool calling agent
agent = create_tool_calling_agent(llm, tools, prompt)

# 创建 AgentExecutor，开启返回中间步骤
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=5,
    return_intermediate_steps=True   # 关键：返回中间步骤
)

def run_agent_with_steps(question: str) -> Dict[str, Any]:
    """运行智能体，返回包含 intermediate_steps 的完整结果"""
    result = agent_executor.invoke({"input": question})
    
    # 格式化 intermediate_steps
    formatted_steps = []
    for step in result.get("intermediate_steps", []):
        # step 是 (AgentAction, observation) 元组
        if isinstance(step, tuple) and len(step) >= 2:
            action_obj, observation = step[0], step[1]
            formatted_steps.append({
                "action": {
                    "tool": action_obj.tool if hasattr(action_obj, 'tool') else "unknown",
                    "tool_input": action_obj.tool_input if hasattr(action_obj, 'tool_input') else "",
                    "log": action_obj.log if hasattr(action_obj, 'log') else ""
                },
                "observation": str(observation)
            })
    
    return {
        "input": result.get("input", question),
        "output": result.get("output", ""),
        "intermediate_steps": formatted_steps
    }

if __name__ == "__main__":
    test_question = "宽带红灯是什么意思？"
    print(f"\n{'='*60}\n测试问题: {test_question}\n{'='*60}")
    result = run_agent_with_steps(test_question)
    print(f"\n最终答案:\n{result['output']}")
    print(f"\n中间步骤数量: {len(result['intermediate_steps'])}")
    for i, step in enumerate(result['intermediate_steps']):
        print(f"\n步骤 {i+1}:")
        print(f"  工具: {step['action']['tool']}")
        print(f"  输入: {step['action']['tool_input']}")
        print(f"  观察: {step['observation'][:100]}...")