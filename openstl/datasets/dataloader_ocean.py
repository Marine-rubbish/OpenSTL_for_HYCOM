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
                 idx_in, idx_out, step=1, levels=['0'], stats=None, width_pad=0, height_pad=0,
                 transform_data=None, transform_labels=None, use_augment=False, normalize=False):
        super().__init__()
        self.mean = None
        self.std = None
        self.data_root = data_root
        self.var_name = var_name
        # 保存训练时间范围
        self.training_time = training_time
        
        npy_filename = r'E:/HYCOM/mega_hycom_data_without_nan.npy'
        self.shape = (73049, 4, 76, 114)  # 默认形状
        self.npy_filename = npy_filename  # 仅保存路径，避免在子进程间传递大数组
        self.data = None  # 延迟加载 memmap，见 __getitem__
        self.data = self._load_data_npy(npy_filename, self.shape)
        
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
        
        self.width_pad = width_pad
        self.height_pad = height_pad
        self.transform_data = transform_data
        self.transform_labels = transform_labels
        self.use_augment = use_augment

        if levels == 'all':
            levels = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0,
                      20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0,
                      70.0, 80.0, 90.0, 100.0, 125.0, 150.0, 200.0,
                      250.0, 300.0, 350.0, 400.0, 500.0,
                      600.0, 700.0, 800.0, 900.0, 1000.0,
                      1250.0, 1500.0, 2000.0, 2500.0, 3000.0,
                      4000.0, 5000.0]
        levels = levels if isinstance(levels, list) else [levels]
        levels = [int(level) for level in levels]
        self.levels = levels

        self.valid_idx = np.array(
            range(self.range_start_pos-idx_in[0], self.range_end_pos-idx_out[-1]-1))
        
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

    # def _ensure_memmap(self):
    #     """
    #     在 worker 进程中按需打开大文件（.npy / memmap）。
    #     要求在 __init__ 中设置 self.npy_filename (文件路径) 和 self.shape (可选)。
    #     """
    #     if getattr(self, 'data', None) is not None:
    #         return

    #     import numpy as np
    #     fname = getattr(self, 'npy_filename', None)
    #     shape = getattr(self, 'shape', None)

    #     if fname is None:
    #         raise RuntimeError("HYCOMDataset.npy_filename 未设置，无法在 worker 中打开 memmap。请在 Dataset.__init__ 中设置 self.npy_filename。")

    #     try:
    #         # 优先使用 np.load(..., mmap_mode='r') 以正确处理 .npy header
    #         arr = np.load(fname, mmap_mode='r')
    #         # 如果 shape 已知且不匹配，尝试 reshape（仅在合理时）
    #         if shape is not None and arr.shape != shape:
    #             try:
    #                 arr = arr.reshape(shape)
    #             except Exception:
    #                 # 忽略 reshape 失败，保持原始 arr
    #                 pass
    #         self.data = arr
    #     except Exception:
    #         # 回退到 np.memmap （需要 shape）
    #         if shape is None:
    #             raise RuntimeError(f"无法用 np.load 打开 {fname}，且未提供 shape 以使用 np.memmap。错误详情：{Exception}")
    #         self.data = np.memmap(fname, dtype=np.float32, mode='r', shape=shape)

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
    
    def __getitem__(self, index):
        """
        Get item by index, loading data and labels from npy memmap.
        ---
        Args:
            index (int): Index of the item to retrieve.

        Returns:
            tuple: A tuple containing the data and labels tensors.
        """
        # t0 = time.time()
        # 通过 valid_idx 映射到实际数据索引
        # self._ensure_memmap()
        index = self.valid_idx[index]
        index = int(index)
    
        # print(f"Loading data at index: {index}, newest filename: {self.file_names[index]}\n")

        file_in_start = index + self.idx_in[0]
        file_in_end = index + self.idx_in[-1] + 1
        file_out_start = index + self.idx_out[0]
        file_out_end = index + self.idx_out[-1] + 1
        # t1 = time.time()

        data = self.data[file_in_start:file_in_end]
        labels = self.data[file_out_start:file_out_end]
        # data = torch.nan_to_num(torch.from_numpy(data), nan=0.0)
        # labels = torch.nan_to_num(torch.from_numpy(labels), nan=0.0)
        # t2 = time.time()
        
        data = torch.from_numpy(data).float()  # shape: [T_in, C, H, W]
        labels = torch.from_numpy(labels).float()  # shape: [T_out, C, H, W]

        if self.width_pad > 0 or self.height_pad > 0:
            data = F.pad(data, (self.width_pad, self.width_pad, self.height_pad, self.height_pad), mode='constant', value=0)
            labels = F.pad(labels, (self.width_pad, self.width_pad, self.height_pad, self.height_pad), mode='constant', value=0)
        # t3 = time.time()
        # print('data shape after pad:', data.shape)
        if self.use_augment:
            len_data = self.idx_in.shape[0]
            seqs = self._augment_seq(torch.cat([data, labels], dim=0), crop_scale=0.96)
            data = seqs[:len_data, ...]
            labels = seqs[len_data:, ...]
        # print('Data NaN:', data.isnan().any(), 'Labels NaN:', labels.isnan().any())
        # print(f"getitem idx={index} slice={(t1-t0):.4f}s nan={(t2-t1):.4f}s pad={(t3-t2):.4f}s")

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
              step=1,width_pad=0, height_pad=0,
              levels=['0'],persistent_workers=False,
              distributed=False, use_augment=False, use_prefetcher=False, drop_last=False,
              **kwargs):

    assert data_split in ['5_625', '2_8125', '1_40625']

    train_set = HYCOMDataset(data_root=data_root,
                                    var_name=var_name,
                                    training_time=train_time,
                                    idx_in=idx_in,
                                    idx_out=idx_out,width_pad=width_pad, height_pad=height_pad,
                                    step=step, levels=levels, use_augment=use_augment)
    val_set = HYCOMDataset(data_root=data_root,
                                    var_name=var_name, 
                                    training_time=val_time,
                                    idx_in=idx_in,
                                    idx_out=idx_out,width_pad=width_pad, height_pad=height_pad,
                                    step=step, levels=levels, use_augment=False,
                                    stats=train_set.stats)
    test_set = HYCOMDataset(data_root=data_root,
                                    var_name=var_name,
                                    training_time=test_time,
                                    idx_in=idx_in,
                                    idx_out=idx_out,width_pad=width_pad, height_pad=height_pad,
                                    step=step, levels=levels, use_augment=False,
                                    stats=train_set.stats)

    dataloader_train = create_loader(train_set,
                                     batch_size=batch_size,
                                     shuffle=False, is_training=True,
                                     pin_memory=True, drop_last=True,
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
    step, levels = 1, 0
    dataloader_train, _, _ = \
        load_data(batch_size=4,
                val_batch_size=1,
                test_batch_size=1,
                data_root='E:/HYCOM/merged_3hr_hycom_2000_2024',
                num_workers=0, var_name=var_name,
                train_time=['2000', '2019'],
                val_time=['2020', '2021'],
                test_time=['2022', '2024'],
                idx_in=range(-pre_seq_length+1, 1),
                idx_out=range(1, aft_seq_length+1),
                step=step, levels=levels, use_augment=True, persistent_workers=False)
        
    for i, (x, y) in enumerate(dataloader_train):
        print(f"Batch {i}: x.shape={x.shape}, y.shape={y.shape}")
        if i >= 2:
            break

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
        
        # print(f"\nSample {i}:")
        # print(f"  actual_index: {actual_index}")
        # print(f"  input files: {file_in_start} to {file_in_end-1} (需要 {file_in_end - file_in_start} 个)")
        # print(f"  output files: {file_out_start} to {file_out_end-1} (需要 {file_out_end - file_out_start} 个)")
        # print(f"  file_num: {dataset.file_num}")
        # print(f"  input valid: {file_in_end <= dataset.file_num}")
        # print(f"  output valid: {file_out_end <= dataset.file_num}")
        # print(dataset.file_names[file_out_start:file_out_end])  # 打印实际文件名
        
        # if file_out_end > dataset.file_num:
        #     print(f"  ❌ 输出文件超出范围！需要到 {file_out_end-1}，但只有 {dataset.file_num-1}")
        
        # try:
        #     data, label = dataset[i]
        #     print(f"  ✅ 成功加载: data.shape={data.shape}, label.shape={label.shape}")
        # except Exception as e:
        #     print(f"  ❌ 加载失败: {e}")
