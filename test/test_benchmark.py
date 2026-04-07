# test/test_benchmark.py

import requests
import time
import concurrent.futures
import statistics
import json
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 配置
API_BASE = "http://localhost:8000"
CONCURRENT_REQUESTS = 5        # 并发请求数（从5开始，避免压垮CPU）
TEST_QUESTIONS = [
    "宽带红灯怎么办？",
    "129元5G套餐包含什么内容？",
    "忘记宽带密码怎么办？",
    "5G套餐超出流量怎么收费？",
    "宽带网速慢怎么解决？",
]

# ========== 单次请求函数 ==========
def send_rag_request(question: str):
    """调用 RAG 接口，返回耗时和响应内容"""
    payload = {
        "prompt": question,
        "max_tokens": 200,
        "temperature": 0.7
    }
    start = time.time()
    try:
        resp = requests.post(f"{API_BASE}/chat_rag", json=payload, timeout=120)
        elapsed = time.time() - start
        if resp.status_code == 200:
            data = resp.json()
            return {
                "success": True,
                "elapsed": elapsed,
                "response": data.get("response", ""),
                "sources": data.get("sources", []),
                "output_len": data.get("output_len", 0)
            }
        else:
            return {"success": False, "elapsed": elapsed, "error": resp.text}
    except Exception as e:
        return {"success": False, "elapsed": time.time() - start, "error": str(e)}

def send_agent_request(question: str):
    """调用 Agent 接口，返回耗时和响应内容"""
    payload = {
        "prompt": question,
        "max_tokens": 512,
        "temperature": 0.7
    }
    start = time.time()
    try:
        resp = requests.post(f"{API_BASE}/agent", json=payload, timeout=120)
        elapsed = time.time() - start
        if resp.status_code == 200:
            data = resp.json()
            return {
                "success": True,
                "elapsed": elapsed,
                "response": data.get("output", ""),
                "steps": len(data.get("intermediate_steps", [])),
                "output_len": len(data.get("output", "")) // 2
            }
        else:
            return {"success": False, "elapsed": elapsed, "error": resp.text}
    except Exception as e:
        return {"success": False, "elapsed": time.time() - start, "error": str(e)}

def run_benchmark(endpoint_type: str, num_requests: int, questions: list):
    """并发执行基准测试"""
    print(f"\n开始测试 {endpoint_type.upper()} 接口，并发数: {num_requests}")
    
    send_func = send_rag_request if endpoint_type == "rag" else send_agent_request
    results = []
    
    # 为每个并发分配一个问题（轮询分配）
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_requests) as executor:
        futures = []
        for i in range(num_requests):
            question = questions[i % len(questions)]
            futures.append(executor.submit(send_func, question))
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    
    return results

def analyze_results(results, endpoint_type: str):
    """分析结果，计算性能指标"""
    success_results = [r for r in results if r["success"]]
    total = len(results)
    success_count = len(success_results)
    
    if success_count == 0:
        print(f"{endpoint_type} 所有请求失败！")
        return
    
    delays = [r["elapsed"] for r in success_results]
    output_lengths = [r.get("output_len", 0) for r in success_results]
    
    print(f"\n========== {endpoint_type.upper()} 测试结果 ==========")
    print(f"总请求数: {total}")
    print(f"成功数: {success_count}")
    print(f"成功率: {success_count/total*100:.2f}%")
    print(f"平均延迟: {statistics.mean(delays):.2f} 秒")
    print(f"中位数延迟: {statistics.median(delays):.2f} 秒")
    print(f"最小延迟: {min(delays):.2f} 秒")
    print(f"最大延迟: {max(delays):.2f} 秒")
    if len(delays) > 1:
        print(f"标准差: {statistics.stdev(delays):.2f} 秒")
    print(f"平均输出长度: {statistics.mean(output_lengths):.0f} 字符")
    print(f"总耗时（最长请求）: {max(delays):.2f} 秒")
    print("=" * 50)
    
    # 记录第一个成功响应的内容样例（用于质量评估）
    if success_results:
        sample = success_results[0]
        print(f"\n回答样例:\n{sample.get('response', '')[:200]}...")
        if endpoint_type == "rag" and "sources" in sample:
            print(f"引用来源数: {len(sample['sources'])}")
        if endpoint_type == "agent" and "steps" in sample:
            print(f"推理步骤数: {sample['steps']}")
    
    return {
        "endpoint": endpoint_type,
        "success_rate": success_count/total*100,
        "avg_latency": statistics.mean(delays),
        "p50_latency": statistics.median(delays),
        "p99_latency": max(delays),
        "total_requests": total,
        "success_count": success_count,
        "sample_response": success_results[0].get("response", "")[:200] if success_results else ""
    }

def save_report(rag_stats, agent_stats):
    """保存测试报告到文件"""
    report = {
        "timestamp": datetime.now().isoformat(),
        "rag": rag_stats,
        "agent": agent_stats,
        "conclusion": {}
    }
    
    # 添加对比结论
    if rag_stats and agent_stats:
        report["conclusion"] = {
            "latency_comparison": f"Agent 比 RAG 慢 {agent_stats['avg_latency'] - rag_stats['avg_latency']:.2f} 秒",
            "latency_ratio": f"Agent 延迟是 RAG 的 {agent_stats['avg_latency']/rag_stats['avg_latency']:.2f} 倍",
            "recommendation": "对于简单知识问答使用 RAG 接口，对于需要工具调用或多步推理使用 Agent 接口"
        }
    
    with open("logs/benchmark_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\n报告已保存到 logs/benchmark_report.json")

def run_parameter_sweep():
    """参数扫描：测试不同并发数下的性能"""
    print("\n" + "="*60)
    print("参数扫描：不同并发数下的性能表现")
    print("="*60)
    
    concurrency_levels = [1, 3, 5, 8]
    rag_results = []
    agent_results = []
    
    for concurrency in concurrency_levels:
        print(f"\n--- 并发数: {concurrency} ---")
        rag_stats = analyze_results(run_benchmark("rag", concurrency, TEST_QUESTIONS), "rag")
        agent_stats = analyze_results(run_benchmark("agent", concurrency, TEST_QUESTIONS), "agent")
        
        if rag_stats:
            rag_results.append({"concurrency": concurrency, **rag_stats})
        if agent_stats:
            agent_results.append({"concurrency": concurrency, **agent_stats})
    
    # 保存扫描结果
    sweep_report = {
        "timestamp": datetime.now().isoformat(),
        "concurrency_scan": {
            "rag": rag_results,
            "agent": agent_results
        },
        "optimal_concurrency": {
            "rag": min(rag_results, key=lambda x: x["avg_latency"])["concurrency"] if rag_results else 1,
            "agent": min(agent_results, key=lambda x: x["avg_latency"])["concurrency"] if agent_results else 1
        }
    }
    
    with open("logs/concurrency_sweep.json", "w", encoding="utf-8") as f:
        json.dump(sweep_report, f, indent=2, ensure_ascii=False)
    print("\n参数扫描结果已保存到 logs/concurrency_sweep.json")

if __name__ == "__main__":
    print("="*60)
    print("智能客服系统性能基准测试")
    print(f"API地址: {API_BASE}")
    print(f"测试问题数: {len(TEST_QUESTIONS)}")
    print("="*60)
    
    # 1. 预热请求
    print("\n预热请求（确保模型已加载）...")
    send_rag_request("测试")
    send_agent_request("测试")
    time.sleep(2)
    
    # 2. 单次基准测试
    print("\n" + "="*60)
    print("第一阶段：单次基准测试")
    print("="*60)
    
    print("\n测试 RAG 接口...")
    rag_results = run_benchmark("rag", CONCURRENT_REQUESTS, TEST_QUESTIONS)
    rag_stats = analyze_results(rag_results, "rag")
    
    print("\n测试 Agent 接口...")
    agent_results = run_benchmark("agent", CONCURRENT_REQUESTS, TEST_QUESTIONS)
    agent_stats = analyze_results(agent_results, "agent")
    
    # 3. 保存报告
    save_report(rag_stats, agent_stats)
    
    # 4. 参数扫描（可选，耗时较长）
    run_parameter_sweep()