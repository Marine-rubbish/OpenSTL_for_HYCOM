import numpy as np
import os
import matplotlib.pyplot as plt

npy_dirname = r'D:\HYCOM\all_deps_years'
npy_filename = 'hycom_data_all_deps_2000.npy'
npy_filepath = os.path.join(npy_dirname, npy_filename)
shape = (2928, 4*40, 76, 114)  # (time, depth, lat, lon)

stats = np.load('E:/HYCOM/mega_hycom_data_all_deps_stats_full.npy', allow_pickle=True).item()

if __name__ == '__main__':
    data = np.memmap(npy_filepath, dtype=np.float32, mode='r', shape=shape)
    print("Data shape:", data.shape)
    print("Expected shape:", shape)
    assert data.shape == shape, "Data shape does not match expected shape"
    
    tmp = data[0, 3*40:, :, :]
    tmp = tmp.reshape(-1, 1)
    tmp = tmp*stats['salinity']['std'] + stats['salinity']['mean']

    # Plotting a sample slice
    plt.figure(figsize=(12, 6))
    plt.hist(tmp, bins=50)
    plt.title('HYCOM Data - Depth Slice at Time 0')
    plt.xlabel('Salinity')
    plt.ylabel('Density')
    plt.show()