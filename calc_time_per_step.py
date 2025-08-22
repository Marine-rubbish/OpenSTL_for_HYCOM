# 理论最佳情况 (Tensor Cores, 高度优化)
flops = 0.131e12  # 0.131 TFLOPs
rtx3070_peak = 163e12  # 163 TFLOPS
time_best = flops / rtx3070_peak
print(f"理论最佳: {time_best*1000:.2f} ms")  # ~0.8 ms

# 实际深度学习场景 (Mixed Precision)
rtx3070_realistic = 40e12  # 40 TFLOPS
time_realistic = flops / rtx3070_realistic  
print(f"Mixed Precision: {time_realistic*1000:.2f} ms")  # ~3.3 ms

# 普通 FP32 训练
rtx3070_fp32 = 20e12  # 20 TFLOPS
time_fp32 = flops / rtx3070_fp32
print(f"FP32 训练: {time_fp32*1000:.2f} ms")  # ~6.6 ms

# 考虑内存带宽和实际利用率 (60-80%)
efficiency = 0.7  # 70% 利用率
time_actual = time_realistic / efficiency
print(f"实际预期: {time_actual*1000:.2f} ms")  # ~4.7 ms