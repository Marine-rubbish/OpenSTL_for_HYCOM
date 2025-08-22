import warnings
warnings.filterwarnings("ignore")

import random
import numpy as np
import os.path as osp
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from openstl.datasets.utils import create_loader
import tqdm
import glob
from datetime import datetime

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
        # 构造起始、结束时间
        start = datetime(int(self.training_time[0]), 1, 1)
        end   = datetime(int(self.training_time[1]), 12, 31)

        # 列出所有 merged_*.nc，按日期过滤
        all_files = sorted(glob.glob(osp.join(self.data_root, 'merged_*.nc')))
        self.file_names = []
        for fpath in all_files:
            fname = osp.basename(fpath)
            # merged_YYYYMMDD.nc → YYYYMMDD
            date_str = fname.replace('merged_', '').replace('.nc', '')
            dt = datetime.strptime(date_str, '%Y%m%d%H')
            if start <= dt and dt <= end:
                self.file_names.append(fpath)
        # self.file_names = sorted(glob.glob(osp.join(data_root, '*.nc')))
        self.file_num = len(self.file_names)
        self.idx_in = np.array(idx_in)
        self.idx_out = np.array(idx_out)
        self.stats = stats
        if self.stats is None:
            self._compute_statistics()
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
            range(-idx_in[0], self.file_num-idx_out[-1]-1))
        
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

    # def _load_data_xarray(self, data_name, levels):
    #     """Loading full data with xarray"""
    #     pattern = osp.join(self.data_root, '*.nc')
    #     files = sorted(glob.glob(pattern))
    #     if not files:
    #         print(f"Warning: No files found for pattern {pattern}.")
    #         assert False and f'Please check the data path {self.data_root}/{data_name}/*.nc'
    #     dataset = xr.open_mfdataset(files, combine='by_coords')
        
    #     # print(list(dataset.data_vars))# 仅变量名
    #     # print(dataset.coords)         # 坐标（例如 time/lat/lon）
    #     # print(dataset.indexes)
    #     pass

    #     if 'time' not in dataset.indexes:
    #         dataset = dataset.expand_dims(dim={"time": 1}, axis=0)
    #     else:
    #         dataset = dataset.sel(time=slice(*self.training_time))
    #         dataset = dataset.isel(time=slice(None, -1, self.step))
    #         self.time_size = dataset.dims['time']

    #     if 'depth' not in dataset.indexes:
    #         dataset = dataset.expand_dims(dim={"depth": 1}, axis=1)
    #     else:
    #         dataset = dataset.sel(depth=np.array(levels))

    #     if data_name in data_keys_map:
    #         data = dataset.get(data_keys_map[data_name]).values
    #     else:
    #         data = dataset.get(data_name).values
            
    #     # 排除 NaN 影响，使用 nanmean 和 nanstd
    #     mean = np.nanmean(data).reshape(1, 1, 1, 1)
    #     std  = np.nanstd(data).reshape(1, 1, 1, 1)
    #     data = data.squeeze()  # remove single-dimensional entries
    #     # create a mask: 0 where data is NaN, 1 elsewhere
    #     mask = np.where(np.isnan(data), 0, 1).astype(np.float32)
    #     # optionally replace NaNs in data (e.g., with zero) before normalization
    #     data = np.nan_to_num(data, nan=0.0)

    #     # mean = dataset.mean('time').mean(('lat', 'lon')).compute()[data_name].values
    #     # std = dataset.std('time').mean(('lat', 'lon')).compute()[data_name].values
    #     data = (data - mean) / std

    #     return data, mask, mean, std

    def _augment_seq(self, seqs, crop_scale=0.96):
        """Augmentations as a video sequence"""
        _, _, h, w = seqs.shape  # original shape, e.g., [4, 1, 128, 256]
        seqs = F.interpolate(seqs, scale_factor=1 / crop_scale, mode='bilinear')
        _, _, ih, iw = seqs.shape
        # Random Crop
        x = np.random.randint(0, ih - h + 1)
        y = np.random.randint(0, iw - w + 1)
        seqs = seqs[:, :, x:x+h, y:y+w]
        # Random Flip
        if random.randint(0, 1):
            seqs = torch.flip(seqs, dims=(3, ))  # horizontal flip
        return seqs

    def __len__(self):
        return self.valid_idx.shape[0]

    def __getitem__(self, index):
        """
        Get item by index, loading data and labels from xarray datasets.
        ---
        Args:
            index (int): Index of the item to retrieve.

        Returns:
            tuple: A tuple containing the data and labels tensors.
        """
        index = self.valid_idx[index]
        
        # 处理不同类型的 index 输入
        if isinstance(index, torch.Tensor):
            index = int(index.item())
        elif isinstance(index, (np.ndarray, list, tuple)):
            # if a batched/array index is passed, use the first element (matches previous behavior)
            index = int(index[0])
        elif isinstance(index, (np.integer)):
            index = int(index)
        else:
            try:
                index = int(index)
            except Exception:
                raise TypeError(f"Unsupported index type: {type(index)}")
        # print(f"Loading data at index: {index}, newest filename: {self.file_names[index]}\n")

        file_in_idx = slice(int(index + self.idx_in[0]), int(index + self.idx_in[-1]) + 1)
        file_out_idx = slice(int(index + self.idx_out[0]), int(index + self.idx_out[-1]) + 1)
        
        data_ds = xr.open_mfdataset(self.file_names[file_in_idx], combine='by_coords', compat='override', coords='minimal')
        labels_ds = xr.open_mfdataset(self.file_names[file_out_idx], combine='by_coords', compat='override', coords='minimal')

        if self.levels is not None:
            data_ds = data_ds.sel(depth=self.levels)
            labels_ds = labels_ds.sel(depth=self.levels)
        for i, name in enumerate(self.var_name):
            if name in data_ds.data_vars:
                data = data_ds[name].values
                labels = labels_ds[name].values
                data = (data - self.stats[name]['mean']) / self.stats[name]['std']
                labels = (labels - self.stats[name]['mean']) / self.stats[name]['std']
            else:
                raise ValueError(f"Variable {name} not found in dataset.")
            # 在通道维度（axis=1）上堆叠
            d = data if data.ndim == 4 else data[:, np.newaxis, ...]
            l = labels if labels.ndim == 4 else labels[:, np.newaxis, ...]

            if i == 0:
                data_all, labels_all = d, l
            else:
                data_all = np.concatenate((data_all, d), axis=1)
                labels_all = np.concatenate((labels_all, l), axis=1)
        data = torch.tensor(data_all, dtype=torch.float32)
        labels = torch.tensor(labels_all, dtype=torch.float32)
        # replace NaNs with zeros
        data = torch.nan_to_num(data, nan=0.0)
        labels = torch.nan_to_num(labels, nan=0.0)
        if self.pad_size > 0:
            data = F.pad(data, (self.pad_size, self.pad_size, self.pad_size, self.pad_size), mode='reflect')
            labels = F.pad(labels, (self.pad_size, self.pad_size, self.pad_size, self.pad_size), mode='reflect')
        if self.use_augment:
            len_data = self.idx_in.shape[0]
            seqs = self._augment_seq(torch.cat([data, labels], dim=0), crop_scale=0.96)
            data = seqs[:len_data, ...]
            labels = seqs[len_data:, ...]
            pass
        # print('Data NaN:', data.isnan().any(), 'Labels NaN:', labels.isnan().any())
        return data, labels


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
                                     num_workers=num_workers,
                                     distributed=distributed, use_prefetcher=use_prefetcher)
    dataloader_val = create_loader(val_set,
                                    batch_size=val_batch_size,
                                    shuffle=False, is_training=False,
                                    pin_memory=True, drop_last=drop_last,
                                    num_workers=num_workers,
                                    distributed=distributed, use_prefetcher=use_prefetcher)
    dataloader_test = create_loader(test_set,
                                    batch_size=test_batch_size,
                                    shuffle=False, is_training=False,
                                    pin_memory=True, drop_last=drop_last,
                                    num_workers=num_workers,
                                    distributed=distributed, use_prefetcher=use_prefetcher)

    return dataloader_train, dataloader_val, dataloader_test


if __name__ == '__main__':
    from openstl.core import metric
    var_name = ['water_u', 'water_temp', 'water_v', 'salinity']

    pre_seq_length = 24
    aft_seq_length = 1
    step, levels = 1, 0
    dataloader_train, _, dataloader_test = \
        load_data(batch_size=1,
                val_batch_size=1,
                test_batch_size=1,
                data_root='E:/HYCOM/merged_3hr_hycom_2000_2024',
                num_workers=1, var_name=var_name,
                train_time=['2000', '2015'],
                val_time=['2016', '2016'],
                test_time=['2017', '2018'],
                idx_in=range(-pre_seq_length+1, 1),
                idx_out=range(1, aft_seq_length+1),
                step=step, levels=levels, use_augment=True)

    # for data, label in tqdm.tqdm(dataloader_train):
    #     print('train', data.shape, label.shape)
    #     if data.shape[1] < 24:
    #         warnings.warn(f"Skipping short sequence: {data.shape}")
    #         break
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
