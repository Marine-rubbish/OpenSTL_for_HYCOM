import numpy as np
from time import perf_counter
import psutil
import os

# def detailed_performance_analysis():
#     """详细的性能分析"""
#     print("\n=== 详细性能分析 ===")
    
#     import matplotlib.pyplot as plt  # 如果有的话
    
#     num_times = 73049
#     num_vars = 4
#     lat_size = 76
#     lon_size = 114
#     p = r"E:\HYCOM\mega_hycom_data_original.npy"
    
#     mm = np.memmap(p, dtype=np.float32, mode='r', 
#                    shape=(num_times, num_vars, lat_size, lon_size))
    
#     # 测试不同的访问模式
#     batch_size = 25  # 一次读取24个时间点的数据
#     test_cases = [
#         ("顺序访问", lambda i: (i*batch_size, (i+1)*batch_size)),
#         ("跳跃访问", lambda i: (i*100, i*100+batch_size)),  
#         ("随机访问", lambda i: (np.random.randint(0, num_times-batch_size), None)),
#         ("边界访问", lambda i: (max(0, num_times-batch_size-i), num_times-i)),
#     ]
    
#     for test_name, index_func in test_cases:
#         print(f"\n{test_name}:")
#         times = []
        
#         for i in range(20):
#             result = index_func(i)
#             if len(result) == 2 and result[1] is not None:
#                 start_idx, end_idx = result
#             else:
#                 start_idx = result[0]
#                 end_idx = start_idx + batch_size
            
#             # 边界检查
#             start_idx = max(0, min(start_idx, num_times-batch_size))
#             end_idx = min(num_times, start_idx + batch_size)
            
#             t0 = perf_counter()
#             data = np.array(mm[start_idx:end_idx-1])
#             label = np.array(mm[end_idx-1:end_idx])
#             data = np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
#             label = np.nan_to_num(label, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
#             t1 = perf_counter()
            
#             times.append(t1 - t0)
#             del data, label
        
#         times = np.array(times)
#         print(f"  平均: {times.mean():.6f}s")
#         print(f"  最大: {times.max():.6f}s") 
#         print(f"  标准差: {times.std():.6f}s")

def read_slice(filename, dtype, shape, start, size, axis=0):
    """
    从memmap中读取指定轴上的切片，使用offset形式加载（仅支持axis=0，其他轴回退到切片）。
    
    参数:
    - filename: 文件路径
    - dtype: 数据类型
    - shape: 数据形状
    - start: 起始索引
    - size: 切片大小
    - axis: 轴 (默认0，即时间轴)
    
    返回:
    - 切片数据 (numpy.memmap 或其视图)
    """
    if axis >= len(shape):
        raise ValueError("轴超出范围")
    
    itemsize = np.dtype(dtype).itemsize
    
    if axis == 0:
        # 计算offset
        offset = start * np.prod(shape[1:]) * itemsize
        new_shape = (min(size, shape[0] - start),) + shape[1:]
        return np.memmap(filename, dtype=dtype, mode='r', offset=offset, shape=new_shape)
    else:
        # 对于其他轴，使用切片（数据不连续，无法用offset）
        mm = np.memmap(filename, dtype=dtype, mode='r', shape=shape)
        slices = [slice(None)] * len(shape)
        end = min(start + size, shape[axis])
        slices[axis] = slice(start, end)
        return mm[tuple(slices)]

if __name__ == '__main__':
    # detailed_performance_analysis()
    
    # psutil.cpu_percent(interval=1)
    # print(f"CPU 使用率: {psutil.cpu_percent()}%")
    # print(f"内存 使用率: {psutil.virtual_memory().percent}%")
    # avail = psutil.virtual_memory().available
    # print(f"可用内存: {avail / (1024**3):.2f} GB ({avail} bytes)")
    
    # Calculate number of samples in 2000, sampled every 3 hours
    # Calculate number of samples in 2000 hours, sampled every 3 hours
    # num_times = 73056

    # # Path to data, fallback to local if OneDrive not mounted
    # npy_dir = r"C:\Users\10335\OneDrive - Microsoft 365\HYCOM\all_deps_years"
    # # npy_dir = r"D:\HYCOM\all_deps_years"
    # npy_filename = r"hycom_data_all_deps_2000.npy"  # Adjust as needed
    # npy_filename = os.path.join(npy_dir, npy_filename)

    # # Load the data using memmap
    # data = read_slice(npy_filename, dtype=np.float32, shape=(num_times, 4*29, 76, 114), start=20, size=25, axis=0)
    # print(data.shape)  # Should print (25, 116, 76, 114)
    # print(data.dtype)  # Should print float32
    # mm = np.memmap(npy_filename, dtype=np.float32, mode='r', shape=(num_times, 4*29, 76, 114))
    
    pass