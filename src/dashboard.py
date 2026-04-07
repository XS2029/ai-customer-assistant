# src/dashboard.py

import sys
import os
import time
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
from datetime import datetime
import requests
import json

# ========== 设置中文字体（解决乱码） ==========
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 优先使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ========== GPU 监控（保留技能展示） ==========
import pynvml

try:
    pynvml.nvmlInit()
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    mem_info = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
    TOTAL_MEM_MB = mem_info.total / (1024 ** 2)
    print(f"GPU 监控初始化成功，总显存: {TOTAL_MEM_MB:.0f} MB")
except Exception as e:
    print(f"警告: GPU 监控初始化失败 - {e}")
    print("将使用模拟数据（显存占用 = 0 MB）")
    gpu_handle = None
    TOTAL_MEM_MB = 8192  # 假设 8GB

def get_gpu_memory_used_mb():
    if gpu_handle is None:
        return 0
    try:
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
        return mem_info.used / (1024 ** 2)
    except Exception:
        return 0

def get_gpu_temperature():
    if gpu_handle is None:
        return None
    try:
        return pynvml.nvmlDeviceGetTemperature(gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
    except Exception:
        return None

# ========== 通过 API 获取监控数据 ==========
def get_monitor_data(api_url="http://localhost:8000/monitor/queue"):
    """获取请求监控统计摘要"""
    try:
        resp = requests.get(api_url, timeout=5)
        if resp.status_code == 200:
            return resp.json()
        else:
            print(f"获取监控数据失败: HTTP {resp.status_code}")
            return None
    except Exception as e:
        print(f"获取监控数据异常: {e}")
        return None

# ========== 绘图主函数 ==========
def plot_dashboard(save_path="logs/dashboard.png"):
    monitor_data = get_monitor_data()
    if monitor_data is None:
        print("无法获取监控数据，请确保 API 服务正常运行")
        return

    # 提取数据
    total_requests = monitor_data.get("count", 0)
    avg_latency = monitor_data.get("avg_total_time", 0)
    success_rate = monitor_data.get("success_rate", 0)
    recent_records = monitor_data.get("recent_records", [])

    # 延迟列表（最近最多 50 个）
    delays = [r["total_time"] for r in recent_records if "total_time" in r]
    has_requests = len(delays) > 0

    # GPU 数据
    used_mb = get_gpu_memory_used_mb()
    free_mb = TOTAL_MEM_MB - used_mb
    used_percent = (used_mb / TOTAL_MEM_MB) * 100 if TOTAL_MEM_MB > 0 else 0
    temp = get_gpu_temperature()

    # 创建图形：3 个子图（延迟折线图、GPU 柱状图、最近请求表格）
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(3, 1, height_ratios=[2, 1.5, 1.5])
    ax1 = fig.add_subplot(gs[0])  # 延迟折线图
    ax2 = fig.add_subplot(gs[1])  # GPU 显存
    ax3 = fig.add_subplot(gs[2])  # 最近请求表格

    fig.suptitle(f"智能客服系统实时监控面板 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", fontsize=14)

    # ========== 子图1：请求延迟折线图 ==========
    if has_requests:
        ax1.plot(delays, marker='o', linestyle='-', color='blue', linewidth=2)
        ax1.set_title(f"最近请求延迟 (最近 {len(delays)} 次请求)")
        ax1.set_xlabel("请求序号 (从旧到新)")
        ax1.set_ylabel("延迟 (秒)")
        ax1.grid(True, linestyle='--', alpha=0.7)
        if len(delays) > 0:
            avg_delay = sum(delays) / len(delays)
            ax1.axhline(y=avg_delay, color='red', linestyle='--', label=f'平均延迟: {avg_delay:.2f}s')
            ax1.legend()
    else:
        ax1.text(0.5, 0.5, "暂无请求数据\n请先调用 API 接口", transform=ax1.transAxes,
                 ha='center', va='center', fontsize=14)
        ax1.set_title("请求延迟 (等待请求)")

    # 显示总请求数和成功率文本
    ax1.text(0.02, 0.95, f"总请求数: {total_requests} | 成功率: {success_rate:.1f}% | 平均延迟: {avg_latency:.2f}s",
             transform=ax1.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(facecolor='white', alpha=0.8))

    # ========== 子图2：GPU 显存占用（保留技能展示） ==========
    categories = ['显存占用']
    used_vals = [used_mb]
    free_vals = [free_mb]
    ax2.bar(categories, used_vals, label=f'已用 {used_mb:.0f} MB ({used_percent:.1f}%)', color='red')
    ax2.bar(categories, free_vals, bottom=used_vals, label=f'空闲 {free_mb:.0f} MB', color='lightgreen')
    ax2.set_ylabel("显存 (MB)")
    ax2.set_title(f"GPU 显存占用 (总量: {TOTAL_MEM_MB:.0f} MB)")
    ax2.legend()
    if temp is not None:
        ax2.text(0.5, -0.15, f"GPU 温度: {temp} °C", transform=ax2.transAxes,
                 ha='center', fontsize=10, bbox=dict(facecolor='white', alpha=0.8))

    # ========== 子图3：最近请求详细信息表格 ==========
    if recent_records:
        # 只显示最近 5 条（避免表格过大）
        table_data = []
        for rec in recent_records[-5:]:
            timestamp = rec.get("timestamp", "")[-8:]  # 只显示时分秒
            path = rec.get("path", "")
            method = rec.get("method", "")
            status = rec.get("status_code", 0)
            total_time = rec.get("total_time", 0)
            table_data.append([timestamp, method, path, status, f"{total_time:.2f}s"])
        # 表头
        columns = ["时间", "方法", "路径", "状态码", "耗时"]
        # 创建表格
        table = ax3.table(cellText=table_data, colLabels=columns, loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        ax3.axis('off')
        ax3.set_title("最近 5 次请求详情")
    else:
        ax3.text(0.5, 0.5, "暂无请求记录", transform=ax3.transAxes,
                 ha='center', va='center', fontsize=12)
        ax3.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close(fig)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 仪表板已更新: {save_path} "
          f"(请求数={total_requests}, 显存={used_mb:.0f}/{TOTAL_MEM_MB:.0f} MB)")

def main(interval_seconds=5):
    print("性能仪表板已启动，每 {} 秒更新一次图片，保存到 logs/dashboard.png".format(interval_seconds))
    print("提示：请确保 API 服务正在运行（http://localhost:8000），否则无法获取监控数据。按 Ctrl+C 停止。")
    try:
        while True:
            plot_dashboard()
            time.sleep(interval_seconds)
    except KeyboardInterrupt:
        print("\n仪表板已停止。")
        if gpu_handle is not None:
            pynvml.nvmlShutdown()

if __name__ == "__main__":
    main()