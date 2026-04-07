# test/test_agent_api.py

import requests
import json

url = "http://localhost:8000/agent"

# 测试1：知识库查询
payload1 = {
    "prompt": "宽带红灯怎么办",
    "max_tokens": 512,
    "temperature": 0.7
}

print("=" * 60)
print("测试1：知识库查询")
print("=" * 60)
response = requests.post(url, json=payload1)
if response.status_code == 200:
    data = response.json()
    print(f"输入: {data['input']}")
    print(f"\n中间步骤 ({len(data['intermediate_steps'])} 步):")
    for i, step in enumerate(data['intermediate_steps']):
        print(f"\n步骤 {i+1}:")
        print(f"  Action: {step['action'].get('tool', 'unknown')}")
        print(f"  Action Input: {step['action'].get('tool_input', '')}")
        print(f"  Observation: {step['observation'][:100]}...")
    print(f"\n最终答案: {data['output']}")
else:
    print(f"错误: {response.text}")

# 测试2：排队查询
payload2 = {
    "prompt": "上海移动营业厅现在排队人多吗？",
    "max_tokens": 512,
    "temperature": 0.7
}

print("\n" + "=" * 60)
print("测试2：排队查询")
print("=" * 60)
response = requests.post(url, json=payload2)
if response.status_code == 200:
    data = response.json()
    print(f"输入: {data['input']}")
    print(f"\n中间步骤 ({len(data['intermediate_steps'])} 步):")
    for i, step in enumerate(data['intermediate_steps']):
        print(f"\n步骤 {i+1}:")
        print(f"  Action: {step['action'].get('tool', 'unknown')}")
        print(f"  Action Input: {step['action'].get('tool_input', '')}")
        print(f"  Observation: {step['observation'][:100]}...")
    print(f"\n最终答案: {data['output']}")
else:
    print(f"错误: {response.text}")