# test/test_rag.py
import requests
import json

url = "http://localhost:8000/chat_rag"
payload = {
    "prompt": "宽带红灯怎么办",
    "max_tokens": 100,
    "temperature": 0.7
}
response = requests.post(url, json=payload)
if response.status_code == 200:
    data = response.json()
    print("回答:", data["response"])
    print("\n引用来源:")
    for i, src in enumerate(data["sources"]):
        print(f"{i+1}. {src[:100]}...")
    print(f"\n耗时: {data['elapsed_time']:.2f}秒")
else:
    print("错误:", response.text)