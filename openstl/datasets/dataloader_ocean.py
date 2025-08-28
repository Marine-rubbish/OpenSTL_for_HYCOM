import warnings
warnings.filterwarnings("ignore")

import random
import numpy as np
import os
import os.path as osp
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from openstl.datasets.utils import create_loader
import tqdm
import glob
from datetime import datetime
from functools import lru_cache
import time

try:
    import xarray as xr
except ImportError:
    xr = None


class HYCOMDataset(Dataset):
    """HYCOM Dataset <http://arxiv.org/abs/2002.00469>`_

    Args:
        data_root (str): Path to the dataset.
        data_name (str|list): Name(s) of the weather modality in HYCOM.
        training_time (list): The arrange of years for training.
        idx_in (list): The list of input indices.
        idx_out (list): The list of output indices to predict.
        step (int): Sampling step in the time dimension.
        levels (int|list|"all"): Level(s) to use.
        data_split (str): The resolution (degree) of Wheather Bench splits.
        use_augment (bool): Whether to use augmentations (defaults to False).
    """

    def __init__(self, data_root, var_name, training_time,
                 idx_in, idx_out, step=1, levels=['0'], stats=None, pad_size=0,
                 transform_data=None, transform_labels=None, use_augment=False, normalize=False):
        super().__init__()
        self.mean = None
        self.std = None
        self.data_root = data_root
        self.var_name = var_name
        # 保存训练时间范围
        self.training_time = training_time
        
        npy_filename = r'C:\Users\10335\Desktop\mega_hycom_data1.npy'
        self.shape = (73049, 4, 76, 114)  # 默认形状
        self.data = self._load_data_npy(npy_filename, self.shape)  # shape: [time, channels, lat, lon]
        # self.data = np.array(self.data)
        
        # 构造起始、结束时间
        start = datetime(int(self.training_time[0]), 1, 1)
        end   = datetime(int(self.training_time[1]), 12, 31, 23, 59, 59)

        # 列出所有 merged_*.nc，按日期过滤
        all_files = sorted(glob.glob(osp.join(self.data_root, 'merged_*.nc')))
        self.file_names = []
        # 记录范围下标（相对于 all_files 的索引）和位置（相对于 self.file_names 的索引）
        self.range_start_idx = None
        self.range_end_idx = None
        self.range_start_pos = None
        self.range_end_pos = None

        for i, fpath in enumerate(all_files):
            fname = osp.basename(fpath)
            # merged_YYYYMMDD.nc → YYYYMMDD
            date_str = fname.replace('merged_', '').replace('.nc', '')
            dt = datetime.strptime(date_str, '%Y%m%d%H')
            if start <= dt and dt <= end:
                if self.range_start_idx is None:
                    self.range_start_idx = i
                self.range_end_idx = i
                self.file_names.append(fpath)

        # 计算相对于 self.file_names 的起止位置（如果有匹配文件）
        if self.range_start_idx is not None:
            self.range_start_pos = 0
            self.range_end_pos = len(self.file_names) - 1
        else:
            # 没有匹配文件时保持为 None
            self.range_start_pos = None
            self.range_end_pos = None

        # self.file_names = sorted(glob.glob(osp.join(data_root, '*.nc')))
        self.file_num = len(self.file_names)
        self.idx_in = np.array(idx_in)
        self.idx_out = np.array(idx_out)
        self.stats = stats
        # if self.stats is None:
        #     self._compute_statistics()
        self.pad_size = pad_size
        self.transform_data = transform_data
        self.transform_labels = transform_labels
        self.use_augment = use_augment

        if levels == 'all':
            levels = ['50', '250', '500', '600', '700', '850', '925']
        levels = levels if isinstance(levels, list) else [levels]
        levels = [int(level) for level in levels]
        self.levels = levels

        self.valid_idx = np.array(
            range(self.range_start_pos-idx_in[0], self.range_end_pos-idx_out[-1]-1))
        pass

    def _compute_statistics(self):
        """
        计算统计信息 - 改进版：随机采样
        """
        print("Computing statistics...")
        self.stats = {}
        
        # 方法1: 分层采样 - 确保覆盖所有季节
        file_num = len(self.file_names)
        num_samples = max(200, file_num)
        if num_samples >= 365 * 8:  # 至少8年数据，按季节分层
            # sample every 20th file to cover seasons evenly
            ds = xr.open_mfdataset(self.file_names[0:file_num//25:20], combine='by_coords')
            for name in self.var_name:
                if name in ds.data_vars:
                    data = ds[name].values.flatten()
                    values = data[~np.isnan(data)]
                    
                    # 计算基础统计量
                    mean_val = float(np.mean(values))
                    std_val = float(np.std(values))

                    # # 计算分位数，用于检测异常值
                    # q1, q99 = np.percentile(values, [1, 99])
                    
                    self.stats[name] = {
                        'mean': mean_val,
                        'std': std_val
                    }
                    
                    # # 打印详细统计信息
                    # print(f"{name}: mean={mean_val:.4f}, std={std_val:.4f}, "
                    #       f"range=[{q1:.4f}, {q99:.4f}], samples={len(values)}")
                else:
                    warnings.warn(f"Variable {name} not found in dataset.")
        else:
            # TODO: 数据量较小时的处理方法
            pass
        
    # def set_index_from_time_npy(self, time_range=None):
    #     """
    #     根据 data_root 下的 time.npy（或指定文件）按 training_time 选择索引并更新 self.file_names / file_num / valid_idx。
    #     time.npy 可以包含 YYYYMMDDHH / YYYYMMDD / ISO 字符串，或整数时间戳。

    #     用法：
    #         dataset.set_index_from_time_npy()  # 在初始化后调用以基于 time.npy 重建索引（用于 npy 数据存储场景）
    #     """
    #     if time_range is None:
    #         time_range = (self.training_time[0], self.training_time[1])

    #     if time_range[-1] == '2024':
    #         ed_idx = self.

    def _augment_seq(self, seqs, crop_scale=0.96):
        """Augmentations as a video sequence"""
        # seqs shape: [T, C, H, W]
        if not isinstance(seqs, torch.Tensor):
            seqs = torch.tensor(seqs, dtype=torch.float32)
        _, _, h, w = seqs.shape  # original shape, e.g., [T, C, 128, 256]
        # 若 crop_scale 非常接近 1，则跳过插值以避免精度损失
        if crop_scale < 0.999:
            seqs = F.interpolate(seqs, scale_factor=1 / crop_scale, mode='bilinear', align_corners=False)
        _, _, ih, iw = seqs.shape
        # 保证可裁剪
        if ih < h or iw < w:
            # 若插值后仍小于目标尺寸，使用 pad 再裁剪
            pad_h = max(0, h - ih)
            pad_w = max(0, w - iw)
            seqs = F.pad(seqs, (0, pad_w, 0, pad_h), mode='reflect')
            _, _, ih, iw = seqs.shape
        # Random Crop
        x = np.random.randint(0, ih - h + 1) if ih - h > 0 else 0
        y = np.random.randint(0, iw - w + 1) if iw - w > 0 else 0
        seqs = seqs[:, :, x:x+h, y:y+w]
        # Random Horizontal Flip
        if random.randint(0, 1):
            seqs = torch.flip(seqs, dims=(3, ))  # horizontal flip
        return seqs
        # """Augmentations as a video sequence"""
        # _, _, h, w = seqs.shape  # original shape, e.g., [4, 1, 128, 256]
        # seqs = F.interpolate(seqs, scale_factor=1 / crop_scale, mode='bilinear')
        # _, _, ih, iw = seqs.shape
        # # Random Crop
        # x = np.random.randint(0, ih - h + 1)
        # y = np.random.randint(0, iw - w + 1)
        # seqs = seqs[:, :, x:x+h, y:y+w]
        # # Random Flip
        # if random.randint(0, 1):
        #     seqs = torch.flip(seqs, dims=(3, ))  # horizontal flip
        # return seqs

    def __len__(self):
        return self.valid_idx.shape[0]
    
    # # @lru_cache(maxsize=32)  # 缓存最近访问的数据集
    # def _get_dataset_slice(self, start_idx, end_idx):
    #     return xr.open_mfdataset(
    #         self.file_names[start_idx:end_idx],
    #         combine='by_coords'
    #     )

    # # 直接从nc文件中 getitem
    # def __getitem__(self, index):
    #     """
    #     Get item by index, loading data and labels from xarray datasets.
    #     ---
    #     Args:
    #         index (int): Index of the item to retrieve.

    #     Returns:
    #         tuple: A tuple containing the data and labels tensors.
    #     """
    #     index = self.valid_idx[index]
        
    #     # 处理不同类型的 index 输入
    #     if isinstance(index, torch.Tensor):
    #         index = int(index.item())
    #     elif isinstance(index, (np.ndarray, list, tuple)):
    #         # if a batched/array index is passed, use the first element (matches previous behavior)
    #         index = int(index[0])
    #     elif isinstance(index, (np.integer)):
    #         index = int(index)
    #     else:
    #         try:
    #             index = int(index)
    #         except Exception:
    #             raise TypeError(f"Unsupported index type: {type(index)}")
    #     # print(f"Loading data at index: {index}, newest filename: {self.file_names[index]}\n")

    #     file_in_start = index + self.idx_in[0]
    #     file_in_end = index + self.idx_in[-1] + 1
    #     file_out_start = index + self.idx_out[0]
    #     file_out_end = index + self.idx_out[-1] + 1

    #     # st_time = time.time()  # reset time for performance measurement
    #     data_ds = self._get_dataset_slice(file_in_start, file_in_end)
    #     labels_ds = self._get_dataset_slice(file_out_start, file_out_end)
    #     # ed_time = time.time()
    #     # print(f"Data loading time: {ed_time - st_time:.4f} seconds")

    #     if self.levels is not None:
    #         data_ds = data_ds.sel(depth=self.levels)
    #         labels_ds = labels_ds.sel(depth=self.levels)
    #     for i, name in enumerate(self.var_name):
    #         if name in data_ds.data_vars:
    #             data = data_ds[name].values
    #             labels = labels_ds[name].values
    #             data = (data - self.stats[name]['mean']) / self.stats[name]['std']
    #             labels = (labels - self.stats[name]['mean']) / self.stats[name]['std']
    #         else:
    #             raise ValueError(f"Variable {name} not found in dataset.")
    #         # 在通道维度（axis=1）上堆叠
    #         d = data if data.ndim == 4 else data[:, np.newaxis, ...]
    #         l = labels if labels.ndim == 4 else labels[:, np.newaxis, ...]

    #         if i == 0:
    #             data_all, labels_all = d, l
    #         else:
    #             data_all = np.concatenate((data_all, d), axis=1)
    #             labels_all = np.concatenate((labels_all, l), axis=1)
    #     data = torch.tensor(data_all, dtype=torch.float32)
    #     labels = torch.tensor(labels_all, dtype=torch.float32)
    #     # replace NaNs with zeros
    #     data = torch.nan_to_num(data, nan=0.0)
    #     labels = torch.nan_to_num(labels, nan=0.0)
    #     if self.pad_size > 0:
    #         data = F.pad(data, (self.pad_size, self.pad_size, self.pad_size, self.pad_size), mode='reflect')
    #         labels = F.pad(labels, (self.pad_size, self.pad_size, self.pad_size, self.pad_size), mode='reflect')
    #     if self.use_augment:
    #         len_data = self.idx_in.shape[0]
    #         seqs = self._augment_seq(torch.cat([data, labels], dim=0), crop_scale=0.96)
    #         data = seqs[:len_data, ...]
    #         labels = seqs[len_data:, ...]
    #         pass
    #     # print('Data NaN:', data.isnan().any(), 'Labels NaN:', labels.isnan().any())
    #     return data, labels
    
    def __getitem__(self, index):
        """
        Get item by index, loading data and labels from npy memmap.
        ---
        Args:
            index (int): Index of the item to retrieve.

        Returns:
            tuple: A tuple containing the data and labels tensors.
        """
        index = self.valid_idx[index]
        
        index = int(index)
    
        # print(f"Loading data at index: {index}, newest filename: {self.file_names[index]}\n")

        file_in_start = index + self.idx_in[0]
        file_in_end = index + self.idx_in[-1] + 1
        file_out_start = index + self.idx_out[0]
        file_out_end = index + self.idx_out[-1] + 1

        data = self.data[file_in_start:file_in_end]
        labels = self.data[file_out_start:file_out_end]
        
        # replace NaNs with zeros
        # st_time = time.time()  # reset time for performance measurement
        # data = torch.nan_to_num(torch.from_numpy(data), nan=0.0)
        # labels = torch.nan_to_num(torch.from_numpy(labels), nan=0.0)
        # ed_time = time.time()
        # print(f"Data processing time: {ed_time - st_time:.4f} seconds")

        if self.pad_size > 0:
            data = F.pad(data, (self.pad_size, self.pad_size, self.pad_size, self.pad_size), mode='reflect')
            labels = F.pad(labels, (self.pad_size, self.pad_size, self.pad_size, self.pad_size), mode='reflect')
        if self.use_augment:
            len_data = self.idx_in.shape[0]
            seqs = self._augment_seq(torch.cat([data, labels], dim=0), crop_scale=0.96)
            data = seqs[:len_data, ...]
            labels = seqs[len_data:, ...]
            pass
        print('Data NaN:', data.isnan().any(), 'Labels NaN:', labels.isnan().any())

        return data, labels

    # 加载npy文件中的数据
    def _load_data_npy(self, data_filename, data_shape=None):
        """Loading full data with npy"""
        pattern = data_filename
        if not osp.exists(pattern):
            print(f"Warning: No file found for {pattern}.")
            assert False and f'Please check the data path {self.data_root}/{data_name}.npy'
        data = np.memmap(pattern, dtype=np.float32, mode='r', shape=data_shape)
        if data_shape is None:
            assert False and 'Please specify the data shape when loading npy file'
        return data


def load_data(batch_size,
              val_batch_size,
              test_batch_size,
              data_root,
              num_workers=10,
              data_split='5_625',
              var_name=['water_u', 'water_temp', 'water_v', 'salinity'],
              train_time=['1979', '2015'],
              val_time=['2016', '2016'],
              test_time=['2017', '2018'],
              idx_in=[-11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0],
              idx_out=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
              step=1,
              levels=['0'],
              distributed=False, use_augment=False, use_prefetcher=False, drop_last=False,
              **kwargs):

    assert data_split in ['5_625', '2_8125', '1_40625']

    train_set = HYCOMDataset(data_root=data_root,
                                    var_name=var_name,
                                    training_time=train_time,
                                    idx_in=idx_in,
                                    idx_out=idx_out,
                                    step=step, levels=levels, use_augment=use_augment)
    val_set = HYCOMDataset(data_root=data_root,
                                    var_name=var_name, 
                                    training_time=val_time,
                                    idx_in=idx_in,
                                    idx_out=idx_out,
                                    step=step, levels=levels, use_augment=False,
                                    stats=train_set.stats)
    test_set = HYCOMDataset(data_root=data_root,
                                    var_name=var_name,
                                    training_time=test_time,
                                    idx_in=idx_in,
                                    idx_out=idx_out,
                                    step=step, levels=levels, use_augment=False,
                                    stats=train_set.stats)

    dataloader_train = create_loader(train_set,
                                     batch_size=batch_size,
                                     shuffle=False, is_training=True,
                                     pin_memory=True, drop_last=True,
                                     num_workers=num_workers, persistent_workers=False,
                                     distributed=distributed, use_prefetcher=use_prefetcher)
    dataloader_val = create_loader(val_set,
                                    batch_size=val_batch_size,
                                    shuffle=False, is_training=False,
                                    pin_memory=True, drop_last=drop_last,
                                    num_workers=num_workers, persistent_workers=False,
                                    distributed=distributed, use_prefetcher=use_prefetcher)
    dataloader_test = create_loader(test_set,
                                    batch_size=test_batch_size,
                                    shuffle=False, is_training=False,
                                    pin_memory=True, drop_last=drop_last,
                                    num_workers=num_workers, persistent_workers=False,
                                    distributed=distributed, use_prefetcher=use_prefetcher)

    return dataloader_train, dataloader_val, dataloader_test


if __name__ == '__main__':
    from openstl.core import metric
    var_name = ['water_u', 'water_temp', 'water_v', 'salinity']

    pre_seq_length = 24
    aft_seq_length = 1
    step, levels = 1, 0
    dataloader_train, _, _ = \
        load_data(batch_size=4,
                val_batch_size=1,
                test_batch_size=1,
                data_root='E:/HYCOM/merged_3hr_hycom_2000_2024',
                num_workers=8, var_name=var_name,
                train_time=['2000', '2019'],
                val_time=['2020', '2021'],
                test_time=['2022', '2024'],
                idx_in=range(-pre_seq_length+1, 1),
                idx_out=range(1, aft_seq_length+1),
                step=step, levels=levels, use_augment=True)

    target = 18257
    batch_size = 4
    
    # 方法1：直接从dataset获取
    dataset = dataloader_train.dataset
    
    # 计算目标batch对应的样本索引
    start_idx = (target - 1) * batch_size  # 第8759个batch的起始样本索引
    end_idx = start_idx + batch_size
    
    print(f"Dataset length: {len(dataset)}")
    print(f"Dataset file_num: {dataset.file_num}")
    print(f"Dataset valid_idx range: {dataset.valid_idx[0]} to {dataset.valid_idx[-1]}")
    print(f"Target batch {target} corresponds to samples {start_idx}-{end_idx-1}")
    
    # 检查每个样本的有效性
    for i in range(start_idx, min(end_idx, len(dataset))):
        actual_index = dataset.valid_idx[i]
        
        file_in_start = actual_index + dataset.idx_in[0]
        file_in_end = actual_index + dataset.idx_in[-1] + 1
        file_out_start = actual_index + dataset.idx_out[0]
        file_out_end = actual_index + dataset.idx_out[-1] + 1
        
        print(f"\nSample {i}:")
        print(f"  actual_index: {actual_index}")
        print(f"  input files: {file_in_start} to {file_in_end-1} (需要 {file_in_end - file_in_start} 个)")
        print(f"  output files: {file_out_start} to {file_out_end-1} (需要 {file_out_end - file_out_start} 个)")
        print(f"  file_num: {dataset.file_num}")
        print(f"  input valid: {file_in_end <= dataset.file_num}")
        print(f"  output valid: {file_out_end <= dataset.file_num}")
        print(dataset.file_names[file_out_start:file_out_end])  # 打印实际文件名
        
        if file_out_end > dataset.file_num:
            print(f"  ❌ 输出文件超出范围！需要到 {file_out_end-1}，但只有 {dataset.file_num-1}")
        
        try:
            data, label = dataset[i]
            print(f"  ✅ 成功加载: data.shape={data.shape}, label.shape={label.shape}")
        except Exception as e:
            print(f"  ❌ 加载失败: {e}")
        # for item in dataloader_train:
        #     print('train', item[0].shape)
        #     if 'mv' in data_name:
        #         _, log = metric(item[0].cpu().numpy(), item[1].cpu().numpy(),
        #                         channel_names=dataloader_train.dataset.data_name, spatial_norm=True)
        #         print(log)
        #     break
        # for item in dataloader_test:
        #     print('test', item[0].shape)
        #     break
