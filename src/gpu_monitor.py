# src/gpu_monitor.py

import warnings
# 抑制 pynvml 的弃用警告
warnings.filterwarnings("ignore", category=FutureWarning, module="pynvml")

import time
import csv
import os
from datetime import datetime
import pynvml

print("=== GPU 监控脚本启动 ===")

def init_nvml():
    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        print(f"检测到 {device_count} 块 GPU")
        handles = []
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            print(f"  GPU {i}: {name}")
            handles.append(handle)
        return handles
    except Exception as e:
        print(f"NVML 初始化失败: {e}")
        return None

def get_gpu_metrics(handle, gpu_id):
    """只获取显存和温度（避免 Unknown Error）"""
    metrics = {
        "gpu_id": gpu_id,
        "mem_used_mb": None,
        "mem_free_mb": None,
        "mem_total_mb": None,
        "temperature": None
    }
    try:
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        metrics["mem_used_mb"] = round(mem.used / (1024**2), 2)
        metrics["mem_free_mb"] = round(mem.free / (1024**2), 2)
        metrics["mem_total_mb"] = round(mem.total / (1024**2), 2)
    except Exception as e:
        print(f"显存获取失败: {e}")
    try:
        metrics["temperature"] = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    except Exception as e:
        print(f"温度获取失败: {e}")
    return metrics

def write_csv(data, filename="logs/gpu_metrics.csv"):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    file_exists = os.path.isfile(filename)
    with open(filename, 'a', newline='') as f:
        fieldnames = ['timestamp', 'gpu_id', 'mem_used_mb', 'mem_free_mb', 'mem_total_mb', 'temperature']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(data)

def main():
    handles = init_nvml()
    if not handles:
        print("无法获取 GPU 句柄，退出。")
        return
    print("\n开始监控（显存+温度），每10秒采样，按 Ctrl+C 停止\n")
    try:
        while True:
            for i, h in enumerate(handles):
                metrics = get_gpu_metrics(h, i)
                record = {'timestamp': datetime.now().isoformat(), **metrics}
                write_csv(record)
                print(f"[{record['timestamp']}] GPU {i}: 显存 {metrics['mem_used_mb']}/{metrics['mem_total_mb']} MB, 温度 {metrics['temperature']}°C")
            time.sleep(10)
    except KeyboardInterrupt:
        print("\n监控已停止")
    finally:
        pynvml.nvmlShutdown()

if __name__ == "__main__":
    main()