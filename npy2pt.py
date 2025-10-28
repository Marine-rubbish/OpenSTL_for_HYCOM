import os, glob, torch, numpy as np

data_root = r"/mnt/d/HYCOM/all_deps_years"  # 修改为你的路径
out_root = os.path.join(data_root, "pt_files")
os.makedirs(out_root, exist_ok=True)

for npy_path in sorted(glob.glob(os.path.join(data_root, "*.npy"))):
    name = os.path.splitext(os.path.basename(npy_path))[0]
    out_path = os.path.join(out_root, name + ".pt")
    if os.path.exists(out_path):
        print("skip", out_path)
        continue
    print("converting", npy_path, "->", out_path)
    # 使用 mmap_mode='r' 以避免一次性读入过多内存（但最终会复制成连续 tensor）
    arr = np.load(npy_path, mmap_mode='r')
    # 将数据拷贝为连续内存并转换为 torch.Tensor（float32）
    tensor = torch.from_numpy(np.array(arr, copy=True)).float()
    torch.save(tensor, out_path)
    # 释放
    del arr, tensor