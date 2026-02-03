"""
系统资源监控脚本 - 在另一个终端运行，观察资源使用
"""
import psutil
import time
import sys

def monitor_resources():
    print("=" * 70)
    print("System Resource Monitor")
    print("=" * 70)
    print("Monitoring CPU, RAM, and GPU usage...")
    print("Press Ctrl+C to stop\n")
    
    try:
        import torch
        has_torch = True
        has_cuda = torch.cuda.is_available()
    except:
        has_torch = False
        has_cuda = False
    
    iteration = 0
    try:
        while True:
            iteration += 1
            
            # CPU使用率
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # 内存使用
            memory = psutil.virtual_memory()
            
            # 进程信息
            current_process = psutil.Process()
            process_memory = current_process.memory_info().rss / (1024**3)  # GB
            
            # 构建输出
            timestamp = time.strftime("%H:%M:%S")
            output = f"[{timestamp}] Iteration {iteration}\n"
            output += f"  CPU: {cpu_percent:5.1f}% | "
            output += f"RAM: {memory.percent:5.1f}% ({memory.used/(1024**3):5.1f}GB/{memory.total/(1024**3):5.1f}GB) | "
            output += f"Process RAM: {process_memory:.2f}GB"
            
            # GPU信息
            if has_torch and has_cuda:
                gpu_allocated = torch.cuda.memory_allocated(0) / (1024**3)
                gpu_reserved = torch.cuda.memory_reserved(0) / (1024**3)
                output += f" | GPU: {gpu_allocated:.2f}GB/{gpu_reserved:.2f}GB"
            
            print(output)
            
            # 警告
            if memory.percent > 90:
                print(f"  ⚠ WARNING: RAM usage is {memory.percent:.1f}% - may cause swapping!")
            if cpu_percent < 10 and iteration > 5:
                print(f"  ⚠ WARNING: CPU usage is only {cpu_percent:.1f}% - process may be stuck!")
            
            time.sleep(2)
            
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        time.sleep(2)

if __name__ == "__main__":
    try:
        monitor_resources()
    except Exception as e:
        print(f"Failed to start monitoring: {e}")
        sys.exit(1)

