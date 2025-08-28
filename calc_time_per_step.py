# # 理论最佳情况 (Tensor Cores, 高度优化)
# flops = 0.131e12  # 0.131 TFLOPs
# rtx3070_peak = 163e12  # 163 TFLOPS
# time_best = flops / rtx3070_peak
# print(f"理论最佳: {time_best*1000:.2f} ms")  # ~0.8 ms

# # 实际深度学习场景 (Mixed Precision)
# rtx3070_realistic = 40e12  # 40 TFLOPS
# time_realistic = flops / rtx3070_realistic  
# print(f"Mixed Precision: {time_realistic*1000:.2f} ms")  # ~3.3 ms

# # 普通 FP32 训练
# rtx3070_fp32 = 20e12  # 20 TFLOPS
# time_fp32 = flops / rtx3070_fp32
# print(f"FP32 训练: {time_fp32*1000:.2f} ms")  # ~6.6 ms

# # 考虑内存带宽和实际利用率 (60-80%)
# efficiency = 0.7  # 70% 利用率
# time_actual = time_realistic / efficiency
# print(f"实际预期: {time_actual*1000:.2f} ms")  # ~4.7 ms

# import psutil

# # 获取可用内存
# available_memory = psutil.virtual_memory().available / (1024**3)  # GB
# print(f"可用内存: {available_memory:.2f} GB")

import numpy as np
import xarray as xr
import time

# 性能测试示例
def compare_loading_speed():
    # 假设你的数据形状 [time=24, channels=4, lat=76, lon=114]
    data_shape = (24, 4, 76, 114)
    test_data = np.random.randn(*data_shape).astype(np.float32)
    
    # 保存为不同格式
    np.save('test_data.npy', test_data)
    
    # .npy 读取速度
    start = time.time()
    npy_data = np.load('test_data.npy')
    npy_time = time.time() - start
    
    # NetCDF 读取速度（模拟你当前的方式）
    start = time.time()
    folder = 'E:/HYCOM/test'
    filename = f"{folder}/*.nc"
    xr.open_mfdataset(filename, chunks='auto')
    nc_time = time.time() - start  # 通常是 npy_time 的 5-20 倍
    
    print(f".npy 读取时间: {npy_time:.4f}s")
    print(f"NetCDF 读取时间: {nc_time:.4f}s")
    print(f"加速比: {nc_time/npy_time:.1f}x")
    
if __name__ == "__main__":
    compare_loading_speed()
    