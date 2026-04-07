# src/monitor.py

import time
import functools
from collections import deque
from typing import Dict, Any, Optional, Callable, Awaitable
import asyncio
from datetime import datetime

# 全局队列：存储最近 100 条请求记录
request_queue = deque(maxlen=100)

def record_request(
    start_time: float,
    end_time: float,
    ttft: Optional[float],
    path: str,
    method: str,
    status_code: int,
    additional_info: Optional[Dict] = None
) -> Dict[str, Any]:
    """将一次请求的记录添加到队列中"""
    record = {
        "timestamp": datetime.now().isoformat(),
        "start_time": start_time,
        "end_time": end_time,
        "total_time": end_time - start_time,
        "ttft": ttft,
        "path": path,
        "method": method,
        "status_code": status_code,
        "additional_info": additional_info or {}
    }
    request_queue.append(record)
    return record

def monitor_request(func: Callable) -> Callable:
    """
    装饰器：监控异步 FastAPI 路由函数的执行时间。
    用法：@monitor_request
    """
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        start_time = time.time()
        ttft = None  # 云端 API 无法获取首 Token 时间，设为 None
        status_code = 200
        additional_info = {}
        
        try:
            # 执行原函数，获取响应对象（FastAPI 的 Response）
            response = await func(*args, **kwargs)
            # 尝试获取状态码（如果返回的是 Response 对象）
            if hasattr(response, "status_code"):
                status_code = response.status_code
            # 尝试从 kwargs 中获取请求路径（通常路由函数的第一个参数是 Request 对象）
            # 这里简化：从 kwargs 中获取 request 对象
            request = kwargs.get("request")
            path = request.url.path if request else "unknown"
            method = request.method if request else "unknown"
        except Exception as e:
            status_code = 500
            path = "unknown"
            method = "unknown"
            additional_info = {"error": str(e)}
            raise
        finally:
            end_time = time.time()
            record = record_request(
                start_time=start_time,
                end_time=end_time,
                ttft=ttft,
                path=path,
                method=method,
                status_code=status_code,
                additional_info=additional_info
            )
            # 打印队列内容（每次记录后打印，便于实时观察）
            print_queue()
        return response
    return wrapper

def monitor_request_sync(func: Callable) -> Callable:
    """同步版本的装饰器（如果路由是同步函数）"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        ttft = None
        status_code = 200
        additional_info = {}
        try:
            response = func(*args, **kwargs)
            if hasattr(response, "status_code"):
                status_code = response.status_code
            path = "sync_route"
            method = "POST"
        except Exception as e:
            status_code = 500
            additional_info = {"error": str(e)}
            raise
        finally:
            end_time = time.time()
            record = record_request(
                start_time=start_time,
                end_time=end_time,
                ttft=ttft,
                path=path,
                method=method,
                status_code=status_code,
                additional_info=additional_info
            )
            print_queue()
        return response
    return wrapper

def get_queue() -> deque:
    """返回当前队列（只读副本）"""
    return request_queue.copy()

def print_queue():
    """打印队列中所有记录的摘要（最近 100 条）"""
    print("\n========== 请求监控队列 (最近 {} 条) ==========".format(len(request_queue)))
    for i, record in enumerate(request_queue):
        print(f"{i+1}. [{record['method']}] {record['path']} - 状态码: {record['status_code']} - 耗时: {record['total_time']:.3f}s")
    print("============================================\n")

def get_queue_summary() -> Dict:
    """获取队列的统计摘要（用于 API 展示）"""
    if not request_queue:
        return {"count": 0, "avg_total_time": 0, "success_rate": 0}
    total_times = [r["total_time"] for r in request_queue]
    success_count = sum(1 for r in request_queue if r["status_code"] < 400)
    return {
        "count": len(request_queue),
        "avg_total_time": sum(total_times) / len(total_times),
        "min_total_time": min(total_times),
        "max_total_time": max(total_times),
        "success_rate": success_count / len(request_queue) * 100,
        "recent_records": list(request_queue)[-10:]  # 最近10条详情
    }