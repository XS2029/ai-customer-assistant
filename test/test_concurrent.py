# test/test_concurrent.py

import requests
import time
import concurrent.futures
import statistics
import json

# 配置
API_URL = "http://localhost:8000/chat"
CONCURRENT_REQUESTS = 10   # 并发请求数
TEST_PROMPT = "介绍一下上海的移动5G套餐"

def send_request(prompt):
    """发送单个请求，返回耗时和响应中的输出 token 数"""
    payload = {
        "prompt": prompt,
        "max_tokens": 80,
        "temperature": 0.7
    }
    start = time.time()
    try:
        resp = requests.post(API_URL, json=payload, timeout=60)
        elapsed = time.time() - start
        if resp.status_code == 200:
            data = resp.json()
            output_len = data.get("output_len", 0)
            return {"success": True, "elapsed": elapsed, "output_len": output_len}
        else:
            return {"success": False, "elapsed": elapsed, "error": resp.text}
    except Exception as e:
        return {"success": False, "elapsed": time.time() - start, "error": str(e)}

def run_concurrent_test(num_requests, prompt):
    """并发执行多个请求"""
    print(f"开始并发测试：{num_requests} 个请求同时发送...")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_requests) as executor:
        futures = [executor.submit(send_request, prompt) for _ in range(num_requests)]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    return results

def analyze_results(results):
    """分析结果，计算平均延迟、成功率、吞吐量等"""
    success_results = [r for r in results if r["success"]]
    total_requests = len(results)
    success_count = len(success_results)
    
    if success_count == 0:
        print("所有请求失败！")
        return
    
    delays = [r["elapsed"] for r in success_results]
    avg_delay = statistics.mean(delays)
    max_delay = max(delays)
    min_delay = min(delays)
    std_dev = statistics.stdev(delays) if len(delays) > 1 else 0
    
    total_output_tokens = sum(r["output_len"] for r in success_results)
    total_time = max(r["elapsed"] for r in success_results)  # 总耗时取最长请求时间
    throughput_tokens_per_sec = total_output_tokens / total_time if total_time > 0 else 0
    
    print("\n========== 测试结果 ==========")
    print(f"总请求数: {total_requests}")
    print(f"成功数: {success_count}")
    print(f"成功率: {success_count/total_requests*100:.2f}%")
    print(f"平均延迟: {avg_delay:.2f} 秒")
    print(f"最小延迟: {min_delay:.2f} 秒")
    print(f"最大延迟: {max_delay:.2f} 秒")
    print(f"标准差: {std_dev:.2f} 秒")
    print(f"总生成 token 数: {total_output_tokens}")
    print(f"总耗时（最长请求）: {total_time:.2f} 秒")
    print(f"吞吐量: {throughput_tokens_per_sec:.2f} tokens/s")
    print("=============================\n")

if __name__ == "__main__":
    # 先测试单个请求作为基准
    print("单个请求测试（预热）...")
    single_result = send_request(TEST_PROMPT)
    if single_result["success"]:
        print(f"单次请求耗时: {single_result['elapsed']:.2f} 秒")
    else:
        print(f"单次请求失败: {single_result.get('error')}")
    
    # 并发测试
    results = run_concurrent_test(CONCURRENT_REQUESTS, TEST_PROMPT)
    analyze_results(results)
    
    # 可选：将结果保存到文件
    with open("logs/concurrent_test_result.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("详细结果已保存到 logs/concurrent_test_result.json")