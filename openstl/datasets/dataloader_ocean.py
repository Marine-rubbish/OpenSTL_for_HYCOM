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
import time, logging
import h5py

try:
    import xarray as xr
except ImportError:
    xr = None


class HYCOMDataset(Dataset):
    """
    HYCOM Dataset for spatio-temporal forecasting, based on HYCOM ocean data.
    This dataset class loads HYCOM data from .npy files, supporting time-series prediction
    with input and output indices. It handles leap years, data augmentation, and efficient
    loading via memory-mapped arrays. Reference: http://arxiv.org/abs/2002.00469
    ---
    Args:
        data_root (str): Path to the dataset root.
        training_time (list): Training time range.
        file_list (list): Sorted list of .npy file paths.
        data (list): List of memory-mapped arrays for each year's data.
        range_start_pos (int): Global start index for the training range.
        range_end_pos (int): Global end index for the training range.
        base_time (datetime): Base datetime for index calculations (2000-01-01).
        idx_in (np.ndarray): Array of input indices.
        idx_out (np.ndarray): Array of output indices.
        stats (dict): Statistics for normalization.
        width_pad (int): Width padding value.
        height_pad (int): Height padding value.
        transform_data (callable): Data transformation function.
        transform_labels (callable): Labels transformation function.
        use_augment (bool): Augmentation flag.
        valid_idx (np.ndarray): Valid indices for sampling within the range.
    Methods:
        __len__(): Returns the number of valid samples.
        __getitem__(index): Retrieves a sample by index, loading data and labels.
        get_item_seq(index): Retrieves a sample for sequential data (incomplete in code).
        convert_global_index_to_yearly(index): Converts a global index to year and yearly index.
        _load_data_npy(data_filename, data_shape): Loads data from a .npy file using memmap.
        _augment_seq(seqs, crop_scale): Applies augmentations to a sequence of frames.
        __getstate__(): Custom pickle state to exclude large data arrays.
    """

    def __init__(self, data_root, training_time,
                 idx_in, idx_out, num_levels=0, stats=None, width_pad=0, height_pad=0,
                 if_seq=True, transform_data=None, transform_labels=None, use_augment=False):
        super().__init__()
        self.mean = 0
        self.std = 1
        self.data_root = data_root
        # 保存训练时间范围
        self.training_time = training_time
        
        self.file_list = sorted(glob.glob(osp.join(data_root, '*.npy')))
        self.data = []  # 延迟加载 memmap，见 __getitem__
        for idx, file_name in enumerate(self.file_list):
            if self.__is_leap_year(idx):
                shape = (2928, 4*num_levels, 76, 114)  # 默认形状
                self.data.append(self._load_data_npy(file_name, shape))
            else:
                shape = (2920, 4*num_levels, 76, 114)  # 默认形状
                self.data.append(self._load_data_npy(file_name, shape))

        # 构造起始、结束时间
        start = datetime(int(self.training_time[0]), 1, 1)
        end   = datetime(int(self.training_time[1]), 12, 31, 23, 59, 59)
        
        # 记录范围下标（相对于 all_files 的索引）和位置（相对于 self.file_names 的索引）
        self.range_start_pos = None
        self.range_end_pos = None

        self.base_time = datetime(2000, 1, 1)
        
        def _datetime_to_index(dt):
            if dt < self.base_time:
                return 0
            delta = dt - self.base_time
            total_hours = delta.total_seconds() / 3600
            index = int(total_hours // 3)
            return index
        
        # 计算起始和结束位置的全局索引
        self.range_start_pos = _datetime_to_index(start)
        self.range_end_pos = _datetime_to_index(end) + 1

        self.idx_in = np.array(idx_in)
        self.idx_out = np.array(idx_out)
        self.stats = stats
        
        self.width_pad = width_pad
        self.height_pad = height_pad
        self.transform_data = transform_data
        self.transform_labels = transform_labels
        self.use_augment = use_augment

        self.valid_idx = np.array(
            range(self.range_start_pos-idx_in[0], self.range_end_pos-idx_out[-1]))
        
        def load_step_data(start_idx, end_idx):
            """加载一个 step 的数据到内存"""
            data_list = []
            for idx in range(start_idx, end_idx):
                year, yearly_idx = self.convert_global_index_to_yearly(idx)
                data_list.append(self.data[year][yearly_idx])
            return np.stack(data_list, axis=0)  # shape: [T, C, H, W]
        
        # # 预加载 一个step的data到内存
        # self.data_step = load_step_data(self.range_start_pos, self.range_end_pos)
        
        
    def __getstate__(self):
        """确保在 pickling Dataset 时不包含大数组/ memmap，减少 spawn 开销。"""
        state = self.__dict__.copy()
        # 不序列化 data，子进程启动后会在 __getitem__ 中再次打开
        state['data'] = None
        return state
    
    # def __setstate__(self, state):
    #     """子进程反序列化时保持 data 为 None，让 worker 在运行时加载 memmap。"""
    #     self.__dict__.update(state)
    #     self.data = None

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

    def __len__(self):
        return self.valid_idx.shape[0]
    
    def __getitem__(self, index):
        """
        Get item by index, loading data and labels from npy memmap.
        ---
        Args:
            index (int): Index of the item to retrieve.

        Returns:
            tuple: A tuple containing the data and labels tensors.
        """
        # 如果 worker 进程里尚未打开 memmaps，则在第一次 __getitem__ 时重新打开
        if not hasattr(self, '_memmap_ready'):
            try:
                self.reopen_memmaps()
                self._memmap_ready = True
            except Exception as e:
                logging.exception("reopen_memmaps failed in __getitem__: %s", e)
        index = self.valid_idx[index]
        index = int(index)

        file_in_start = index + self.idx_in[0]
        file_in_end = index + self.idx_in[-1] + 1
        file_out_start = index + self.idx_out[0]
        file_out_end = index + self.idx_out[-1] + 1

        # 示例使用（在 __getitem__ 中调用）
        year_in_start, yearly_in_start = self.convert_global_index_to_yearly(file_in_start)
        year_in_end, yearly_in_end = self.convert_global_index_to_yearly(file_in_end)  # 注意 file_in_end 是开区间
        year_out_start, yearly_out_start = self.convert_global_index_to_yearly(file_out_start)
        year_out_end, yearly_out_end = self.convert_global_index_to_yearly(file_out_end)
        # # 可选：打印或记录这些值
        # print(f"Input: year {year_in_start}-{year_in_end}, yearly indices {yearly_in_start}-{yearly_in_end}")
        # print(f"Output: year {year_out_start}-{year_out_end}, yearly indices {yearly_out_start}-{yearly_out_end}")

        if year_in_start == year_in_end:
            data = self.data[year_in_start][yearly_in_start:yearly_in_end, :]
        else:
            tmp1 = self.data[year_in_start][yearly_in_start:]
            tmp2 = self.data[year_in_end][:yearly_in_end]
            data = np.concatenate([tmp1, tmp2], axis=0)

        if year_out_start == year_out_end:
            labels = self.data[year_out_start][yearly_out_start:yearly_out_end, :]
        elif year_out_end > len(self.data)-1:
            labels = self.data[year_out_start][yearly_out_start:, :]
        else:
            tmp1 = self.data[year_out_start][yearly_out_start:]
            tmp2 = self.data[year_out_end][:yearly_out_end]
            labels = np.concatenate([tmp1, tmp2], axis=0)

        data = torch.as_tensor(data)  # shape: [T_in, C, H, W]
        labels = torch.as_tensor(labels)  # shape: [T_out, C, H, W]

        if self.width_pad > 0 or self.height_pad > 0:
            # 合并后一次性 pad，再分割回 data/labels，减少重复操作
            seqs = torch.cat([data, labels], dim=0)  # shape: [T_total, C, H, W]
            seqs = F.pad(seqs, (self.width_pad, self.width_pad, self.height_pad, self.height_pad),
                         mode='constant', value=0)
            len_data = data.shape[0]
            data = seqs[:len_data, ...]
            labels = seqs[len_data:, ...]
        # print('data shape after pad:', data.shape)
        if self.use_augment:
            len_data = self.idx_in.shape[0]
            seqs = self._augment_seq(torch.cat([data, labels], dim=0), crop_scale=0.96)
            data = seqs[:len_data, ...]
            labels = seqs[len_data:, ...]
        # print('Data NaN:', data.isnan().any(), 'Labels NaN:', labels.isnan().any())
        # print(f"total time={(t3-t0):.4f}s")

        return data, labels
    
    def get_item_seq(self, index):
        """
        Get item when data is a continuous sequence, loading data and labels from np.load().
        ---
        Args:
            index (int): Index of the item to retrieve.
        Returns:
            tuple: A tuple containing the data and labels tensors.
        """
        # data 在init中已经加载为一个连续的序列
        index = self.valid_idx[index]
        index = int(index)
        
        # 只加载labels
        file_out_start = index + self.idx_out[0]
        file_out_end = index + self.idx_out[-1] + 1
        year_out_start, yearly_out_start = self.convert_global_index_to_yearly(file_out_start)
        year_out_end, yearly_out_end = self.convert_global_index_to_yearly(file_out_end)
        
        if year_out_start == year_out_end:
            labels = self.data[year_out_start][yearly_out_start:yearly_out_end, :]
        else:
            tmp1 = self.data[year_out_start][yearly_out_start:]
            tmp2 = self.data[year_out_end][:yearly_out_end]
            labels = np.concatenate([tmp1, tmp2], axis=0)

        data = torch.from_numpy(data).float()  # shape: [T_in, C, H, W]
        labels = torch.from_numpy(labels).float()  # shape: [T_out, C, H, W]

        if self.width_pad > 0 or self.height_pad > 0:
            data = F.pad(data, (self.width_pad, self.width_pad, self.height_pad, self.height_pad), mode='constant', value=0)
            labels = F.pad(labels, (self.width_pad, self.width_pad, self.height_pad, self.height_pad), mode='constant', value=0)
        if self.use_augment:
            len_data = self.idx_in.shape[0]
            seqs = self._augment_seq(torch.cat([data, labels], dim=0), crop_scale=0.96)
            data = seqs[:len_data, ...]
            labels = seqs[len_data:, ...]

        return labels
    
    # 换算函数：将全局样本索引 (file_index) 换算成每年 npy 中的年份和年内下标
    # 考虑闰年问题：每3小时一个样本，非闰年365*8=2920，闰年366*8=2928
    def __is_leap_year(self, year):
        return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
    
    def __samples_in_year(self, year):
        return 366 * 8 if self.__is_leap_year(year) else 365 * 8
    
    def convert_global_index_to_yearly(self, index):
        year = 0
        cumulative = 0
        while True:
            samples = self.__samples_in_year(year)
            if cumulative + samples > index:
                yearly_index = index - cumulative
                return year, yearly_index
            cumulative += samples
            year += 1
        return -1, -1  # 理论上不会到达这里

    # 加载npy文件中的数据
    def _load_data_npy(self, data_filename, data_shape=None):
        """Loading full data with npy"""
        pattern = data_filename
        if not osp.exists(pattern):
            print(f"Warning: No file found for {pattern}.")
            assert False and f'Please check the data path {self.data_root}/{data_name}.npy'
        data = np.load(pattern, mmap_mode='r')
        if data_shape is None:
            assert False and 'Please specify the data shape when loading npy file'
        return data
    
    def reopen_memmaps(self):
        """
        Called in each worker process to (re)open memmap arrays locally.
        Avoids relying on pickled memmap objects from the main process.
        """
        # 如果已经有 data 并且是 memmap，直接返回
        if getattr(self, 'data', None):
            # 若 data 中为 None 或空列表，继续打开
            if len(self.data) > 0 and self.data[0] is not None:
                return
        self.data = []
        for idx, file_name in enumerate(self.file_list):
            if self.__is_leap_year(idx):
                shape = (2928, 4 * getattr(self, 'num_levels', 0), 76, 114)
            else:
                shape = (2920, 4 * getattr(self, 'num_levels', 0), 76, 114)
            try:
                self.data.append(self._load_data_npy(file_name, shape))
            except Exception as e:
                # 打印警告但不要崩溃，让 worker 能尽量启动
                print(f"[worker reopen_memmaps] failed open {file_name}: {e}")
                self.data.append(None)


def load_data(batch_size,
              val_batch_size,
              test_batch_size,
              data_root,
              num_workers=10,
              train_time=['1979', '2015'],
              val_time=['2016', '2016'],
              test_time=['2017', '2018'],
              idx_in=[-11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0],
              idx_out=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
              num_levels=29,width_pad=0, height_pad=0,
              persistent_workers=False,
              distributed=False, use_augment=False, use_prefetcher=False, drop_last=False,
              **kwargs):

    train_set = HYCOMDataset(data_root=data_root, training_time=train_time,
                            idx_in=idx_in, idx_out=idx_out, num_levels=num_levels, stats=None, width_pad=width_pad, height_pad=height_pad,
                            transform_data=None, transform_labels=None, use_augment=False)
    val_set = HYCOMDataset(data_root=data_root, training_time=val_time,
                            idx_in=idx_in, idx_out=idx_out, num_levels=num_levels, width_pad=width_pad, height_pad=height_pad,
                            transform_data=None, transform_labels=None, use_augment=False, stats=train_set.stats)
    test_set = HYCOMDataset(data_root=data_root, training_time=test_time,
                            idx_in=idx_in, idx_out=idx_out, num_levels=num_levels, width_pad=width_pad, height_pad=height_pad,
                            transform_data=None, transform_labels=None, use_augment=False, stats=train_set.stats)

    dataloader_train = create_loader(train_set,
                                     batch_size=batch_size,
                                     shuffle=False, is_training=True,
                                     pin_memory=True, drop_last=False,
                                     num_workers=num_workers, persistent_workers=persistent_workers,
                                     distributed=distributed, use_prefetcher=use_prefetcher)
    dataloader_val = create_loader(val_set,
                                    batch_size=val_batch_size,
                                    shuffle=False, is_training=False,
                                    pin_memory=True, drop_last=drop_last,
                                    num_workers=num_workers, persistent_workers=persistent_workers,
                                    distributed=distributed, use_prefetcher=use_prefetcher)
    dataloader_test = create_loader(test_set,
                                    batch_size=test_batch_size,
                                    shuffle=False, is_training=False,
                                    pin_memory=True, drop_last=drop_last,
                                    num_workers=num_workers, persistent_workers=persistent_workers,
                                    distributed=distributed, use_prefetcher=use_prefetcher)

    return dataloader_train, dataloader_val, dataloader_test


if __name__ == '__main__':
    var_name = ['water_u', 'water_temp', 'water_v', 'salinity']

    pre_seq_length = 24
    aft_seq_length = 1
    num_levels = 40
    levels = 0
    dataloader_train, _, dataloader_test = \
        load_data(batch_size=4,
                val_batch_size=1,
                test_batch_size=1,
                # data_root=r'D:\HYCOM\all_deps_years',
                data_root=r'/mnt/d/HYCOM/all_deps_years',
                num_workers=0, var_name=var_name,
                train_time=['2000', '2019'],
                val_time=['2020', '2021'],
                test_time=['2024', '2024'],
                idx_in=range(-pre_seq_length+1, 1),
                idx_out=range(1, aft_seq_length+1),
                num_levels=num_levels, use_augment=True, persistent_workers=False)

    for i, (x, y) in enumerate(dataloader_train):
        print(f"Batch {i}: x.shape={x.shape}, y.shape={y.shape}")
        if(i == 2825):
            pass
        # if i >= 699 and i <= 749:
        #     if i == 729:
        #         pass
        #     # print(x, y)
        #     print(x.isnan().any(), y.isnan().any())
        #     print(torch.all(x == 0), torch.all(y == 0))
        pass
    
    print(len(dataloader_test.dataset))
    pass

    # target = 1000
    # batch_size = 4
    
    # # 方法1：直接从dataset获取
    # dataset = dataloader_train.dataset
    
    # # 计算目标batch对应的样本索引
    # start_idx = (target - 1) * batch_size  # 第8759个batch的起始样本索引
    # end_idx = start_idx + batch_size
    
    # print(f"Dataset length: {len(dataset)}")
    # print(f"Dataset file_num: {dataset.file_num}")
    # print(f"Dataset valid_idx range: {dataset.valid_idx[0]} to {dataset.valid_idx[-1]}")
    # print(f"Target batch {target} corresponds to samples {start_idx}-{end_idx-1}")
    
    # # 检查每个样本的有效性
    # for i in range(start_idx, min(end_idx, len(dataset))):
    #     actual_index = dataset.valid_idx[i]
        
    #     file_in_start = actual_index + dataset.idx_in[0]
    #     file_in_end = actual_index + dataset.idx_in[-1] + 1
    #     file_out_start = actual_index + dataset.idx_out[0]
    #     file_out_end = actual_index + dataset.idx_out[-1] + 1
        
    #     print(f"\nSample {i}:")
    #     print(f"  actual_index: {actual_index}")
    #     print(f"  input files: {file_in_start} to {file_in_end-1} (需要 {file_in_end - file_in_start} 个)")
    #     print(f"  output files: {file_out_start} to {file_out_end-1} (需要 {file_out_end - file_out_start} 个)")
    #     print(f"  file_num: {dataset.file_num}")
    #     print(f"  input valid: {file_in_end <= dataset.file_num}")
    #     print(f"  output valid: {file_out_end <= dataset.file_num}")
    #     print(dataset.file_names[file_out_start:file_out_end])  # 打印实际文件名
        
    #     if file_out_end > dataset.file_num:
    #         print(f"  ❌ 输出文件超出范围！需要到 {file_out_end-1}，但只有 {dataset.file_num-1}")
        
    #     try:
    #         data, label = dataset[i]
    #         print(f"  ✅ 成功加载: data.shape={data.shape}, label.shape={label.shape}")
    #     except Exception as e:
    #         print(f"  ❌ 加载失败: {e}")
