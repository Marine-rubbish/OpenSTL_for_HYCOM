import os
import h5py
import time
import numpy as np

dirname = r'D:\HYCOM\all_deps_years_h5'
filename = 'hycom_data_all_deps_2000.h5'
filepath = os.path.join(dirname, filename)

# 读取测试
with h5py.File(filepath, 'r') as f:
    dset = f['data']
    
    # 同 chunk 读取（假设 chunk 边界对齐）
    start_time = time.time()
    data_same = dset[0:100, 0:100]  # 读取一个完整 chunk
    same_time = time.time() - start_time
    print(f"同 chunk 读取时间: {same_time:.4f}s")
    
    # 跨 chunk 读取（跨越多个 chunk）
    start_time = time.time()
    data_cross = dset[50:150, 50:150]  # 跨越 4 个 chunk
    cross_time = time.time() - start_time
    print(f"跨 chunk 读取时间: {cross_time:.4f}s")
    
    print(f"效率比 (跨/同): {cross_time / same_time:.2f}")