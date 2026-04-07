# src/benchmark.py

"""
性能基准测试脚本
对比不同后端类型在不同并发下的性能表现
"""

import sys
import os
import time
import json
import asyncio
import aiohttp
import concurrent.futures
from typing import Dict, List, Any, Optional
from datetime import datetime
from collections import defaultdict

# 将项目根目录添加到 sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.backend_interface import VLLMBackend, DeepSeekBackend, MockMindieBackend, TransformersBackend

# 测试配置
TEST_QUESTIONS = [
    "宽带红灯怎么办？",
    "129元5G套餐包含什么内容？",
    "忘记宽带密码怎么重置？",
    "5G套餐超出流量如何收费？",
    "宽带网速慢怎么解决？",
    "如何办理5G套餐？",
    "营业厅在哪里？",
    "话费充值有优惠吗？"
]

# 性能测试参数
CONCURRENCY_LEVELS = [1, 3, 5, 8, 10]  # 并发数
REQUESTS_PER_CONCURRENCY = 20          # 每个并发级别的请求总数（每个用户发送的请求数）
WARMUP_REQUESTS = 2                     # 预热请求数


def get_backend_instance(backend_type: str):
    """根据后端类型获取后端实例"""
    if backend_type == "vllm":
        return VLLMBackend(config.MODEL_PATH)
    elif backend_type == "deepseek":
        return DeepSeekBackend()
    elif backend_type == "mock_mindie":
        return MockMindieBackend()
    elif backend_type == "transformers":
        return TransformersBackend(config.MODEL_PATH)
    else:
        raise ValueError(f"未知后端类型: {backend_type}")


def run_single_request_sync(backend, prompt: str, max_tokens: int = 100) -> Dict[str, Any]:
    """同步执行单个请求，返回耗时和结果"""
    start_time = time.perf_counter()
    try:
        response = backend.generate(prompt, max_new_tokens=max_tokens, temperature=0.7)
        elapsed = time.perf_counter() - start_time
        return {
            "success": True,
            "elapsed": elapsed,
            "response_length": len(response)
        }
    except Exception as e:
        elapsed = time.perf_counter() - start_time
        return {
            "success": False,
            "elapsed": elapsed,
            "error": str(e),
            "response_length": 0
        }


def run_benchmark_sync(backend_type: str, concurrency: int, total_requests: int) -> Dict[str, Any]:
    """
    同步并发测试（使用线程池）
    
    参数:
        backend_type: 后端类型名称
        concurrency: 并发数
        total_requests: 总请求数
    
    返回:
        包含性能指标的字典
    """
    backend = get_backend_instance(backend_type)
    
    # 预热（不计入测试结果）
    print(f"  [预热] {backend_type} 后端预热中...")
    for i in range(WARMUP_REQUESTS):
        run_single_request_sync(backend, TEST_QUESTIONS[0], max_tokens=50)
    
    # 准备测试数据（循环使用问题列表）
    prompts = [TEST_QUESTIONS[i % len(TEST_QUESTIONS)] for i in range(total_requests)]
    
    results = []
    start_time = time.perf_counter()
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        # 提交所有任务
        futures = [
            executor.submit(run_single_request_sync, backend, prompt, 100)
            for prompt in prompts
        ]
        # 收集结果
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                results.append({
                    "success": False,
                    "elapsed": 0,
                    "error": str(e),
                    "response_length": 0
                })
    
    total_time = time.perf_counter() - start_time
    
    # 统计分析
    success_results = [r for r in results if r["success"]]
    failed_results = [r for r in results if not r["success"]]
    
    success_count = len(success_results)
    fail_count = len(failed_results)
    
    if success_count == 0:
        return {
            "backend": backend_type,
            "concurrency": concurrency,
            "total_requests": total_requests,
            "success_count": 0,
            "fail_count": fail_count,
            "success_rate": 0,
            "avg_latency": 0,
            "p50_latency": 0,
            "p90_latency": 0,
            "p99_latency": 0,
            "min_latency": 0,
            "max_latency": 0,
            "total_time": total_time,
            "throughput": 0,
            "errors": [r.get("error", "unknown") for r in failed_results[:5]]
        }
    
    latencies = [r["elapsed"] for r in success_results]
    latencies_sorted = sorted(latencies)
    total_response_chars = sum(r["response_length"] for r in success_results)
    
    return {
        "backend": backend_type,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "success_count": success_count,
        "fail_count": fail_count,
        "success_rate": success_count / total_requests * 100,
        "avg_latency": sum(latencies) / len(latencies),
        "p50_latency": latencies_sorted[int(len(latencies_sorted) * 0.5)],
        "p90_latency": latencies_sorted[int(len(latencies_sorted) * 0.9)],
        "p99_latency": latencies_sorted[int(len(latencies_sorted) * 0.99)],
        "min_latency": min(latencies),
        "max_latency": max(latencies),
        "total_time": total_time,
        "throughput": total_requests / total_time,
        "char_per_second": total_response_chars / total_time if total_time > 0 else 0,
        "errors": [r.get("error", "unknown") for r in failed_results[:5]]
    }


def run_full_benchmark(backends: List[str], concurrency_levels: List[int], requests_per_level: int) -> List[Dict]:
    """运行完整的基准测试"""
    all_results = []
    
    print("=" * 80)
    print("性能基准测试")
    print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"后端类型: {backends}")
    print(f"并发级别: {concurrency_levels}")
    print(f"每级请求数: {requests_per_level}")
    print("=" * 80)
    
    for backend in backends:
        print(f"\n📊 测试后端: {backend.upper()}")
        print("-" * 60)
        
        for concurrency in concurrency_levels:
            print(f"  🔄 并发数: {concurrency}...", end=" ", flush=True)
            result = run_benchmark_sync(backend, concurrency, requests_per_level)
            all_results.append(result)
            
            # 实时打印简要结果
            if result["success_count"] > 0:
                print(f"完成 ✅ 成功率: {result['success_rate']:.1f}%, "
                      f"平均延迟: {result['avg_latency']:.2f}s, "
                      f"吞吐量: {result['throughput']:.2f} req/s")
            else:
                print(f"失败 ❌ 所有请求失败")
    
    return all_results


def generate_markdown_table(results: List[Dict]) -> str:
    """生成 Markdown 格式的性能对比表格"""
    # 按后端分组
    grouped = defaultdict(list)
    for r in results:
        grouped[r["backend"]].append(r)
    
    # 表头
    md = "## 性能基准测试结果\n\n"
    md += "| 后端类型 | 并发数 | 请求数 | 成功率 | 平均延迟(s) | P50(s) | P90(s) | P99(s) | 吞吐量(req/s) |\n"
    md += "|----------|--------|--------|--------|-------------|--------|--------|--------|---------------|\n"
    
    for backend in grouped:
        for r in sorted(grouped[backend], key=lambda x: x["concurrency"]):
            md += f"| {backend} | {r['concurrency']} | {r['total_requests']} | {r['success_rate']:.1f}% "
            md += f"| {r['avg_latency']:.2f} | {r['p50_latency']:.2f} | {r['p90_latency']:.2f} "
            md += f"| {r['p99_latency']:.2f} | {r['throughput']:.2f} |\n"
    
    return md


def generate_markdown_report(all_results: List[Dict]) -> str:
    """生成完整的 Markdown 格式测试报告"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    md = f"# 后端性能基准测试报告\n\n"
    md += f"**测试时间**: {timestamp}\n\n"
    
    # 测试配置
    md += "## 测试配置\n\n"
    md += f"- **测试问题数**: {len(TEST_QUESTIONS)}\n"
    md += f"- **每个并发级别请求数**: {REQUESTS_PER_CONCURRENCY}\n"
    md += f"- **并发级别**: {CONCURRENCY_LEVELS}\n\n"
    
    # 详细结果表格
    md += generate_markdown_table(all_results)
    
    # 最佳配置分析
    md += "\n## 最佳性能分析\n\n"
    
    # 找出每个后端的最佳配置（最低平均延迟且成功率 > 90%）
    backends = set(r["backend"] for r in all_results)
    md += "### 各后端最佳性能配置\n\n"
    md += "| 后端类型 | 最佳并发数 | 平均延迟(s) | 吞吐量(req/s) | 成功率 |\n"
    md += "|----------|------------|-------------|---------------|--------|\n"
    
    for backend in backends:
        backend_results = [r for r in all_results if r["backend"] == backend and r["success_rate"] >= 80]
        if backend_results:
            best = min(backend_results, key=lambda x: x["avg_latency"])
            md += f"| {backend} | {best['concurrency']} | {best['avg_latency']:.2f} | {best['throughput']:.2f} | {best['success_rate']:.1f}% |\n"
        else:
            md += f"| {backend} | N/A | N/A | N/A | 0% |\n"
    
    # 总结与建议
    md += "\n## 总结与建议\n\n"
    
    # 找出总体最佳
    valid_results = [r for r in all_results if r["success_rate"] >= 80]
    if valid_results:
        best_overall = min(valid_results, key=lambda x: x["avg_latency"])
        md += f"- **最佳性能后端**: `{best_overall['backend']}` (并发 {best_overall['concurrency']}, 平均延迟 {best_overall['avg_latency']:.2f}s)\n"
    
    # 按类型分析
    md += "\n### 各后端性能特征\n\n"
    for backend in backends:
        backend_results = [r for r in all_results if r["backend"] == backend]
        if not backend_results:
            continue
        avg_success = sum(r["success_rate"] for r in backend_results) / len(backend_results)
        avg_throughput = sum(r["throughput"] for r in backend_results) / len(backend_results)
        md += f"- **{backend}**: 平均成功率 {avg_success:.1f}%, 平均吞吐量 {avg_throughput:.2f} req/s\n"
    
    md += "\n---\n"
    md += "*报告由 benchmark.py 自动生成*\n"
    
    return md


def save_report(md_content: str, filename: str = "logs/benchmark_report.md"):
    """保存 Markdown 报告到文件"""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"\n📄 报告已保存至: {filename}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="后端性能基准测试")
    parser.add_argument("--backends", nargs="+", 
                        default=["deepseek", "mock_mindie"],
                        choices=["vllm", "deepseek", "mock_mindie", "transformers"],
                        help="要测试的后端类型（默认: deepseek mock_mindie）")
    parser.add_argument("--concurrency", nargs="+", type=int,
                        default=CONCURRENCY_LEVELS,
                        help="并发级别列表（默认: 1 3 5 8 10）")
    parser.add_argument("--requests", type=int, default=REQUESTS_PER_CONCURRENCY,
                        help="每个并发级别的请求数（默认: 20）")
    parser.add_argument("--save", action="store_true", default=True,
                        help="保存报告到文件")
    
    args = parser.parse_args()
    
    print("\n🚀 启动性能基准测试...")
    print(f"测试后端: {args.backends}")
    print(f"并发级别: {args.concurrency}")
    print(f"每级请求数: {args.requests}")
    print("")
    
    # 运行测试
    results = run_full_benchmark(args.backends, args.concurrency, args.requests)
    
    # 生成报告
    md_report = generate_markdown_report(results)
    print("\n" + "=" * 80)
    print(md_report)
    
    if args.save:
        save_report(md_report)
    
    # 打印简要总结
    print("\n📊 测试总结:")
    print(f"  共完成 {len(results)} 组测试")
    for r in results:
        status = "✅" if r["success_rate"] >= 80 else "⚠️" if r["success_rate"] > 0 else "❌"
        print(f"  {status} {r['backend']} @ 并发{r['concurrency']}: "
              f"成功率={r['success_rate']:.1f}%, "
              f"平均延迟={r['avg_latency']:.2f}s")


if __name__ == "__main__":
    main()