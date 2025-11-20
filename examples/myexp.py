import os
import torch
from torch.utils.data import Dataset
import openstl.datasets.dataloader_ocean as dataloader_ocean
import multiprocessing as mp
import psutil

# torch.set_num_threads(8)
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
p = psutil.Process(os.getpid())
# p.nice(psutil.REALTIME_PRIORITY_CLASS)  # Windows 高优先级
# 在 Linux 上尝试提升进程优先级（注意：设置实时调度或负 nice 需要 root 权限）
if os.name == 'posix':
    try:
        # 优先尝试设置实时调度（SCHED_FIFO），优先级范围通常为 1-99（需要 root）
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(1))
    except PermissionError:
        # 没有权限时退回到调整 nice 值（-20 为最高优先级，普通用户通常无法设置为负数）
        try:
            p.nice(-20)
        except psutil.AccessDenied:
            try:
                p.nice(-5)  # 尝试一个更温和的提升
            except Exception:
                print('Warning: cannot raise process priority; run as root to set realtime or negative nice.')
    except AttributeError:
        # 如果平台不支持 sched_setscheduler，则尝试调整 nice
        try:
            p.nice(-5)
        except Exception:
            pass

    # 可选：设置 CPU 亲和性为所有可用核（或指定子集以减少干扰）
    try:
        p.cpu_affinity(list(range(mp.cpu_count())))
    except Exception:
        pass

pre_seq_length = 36     # 输入序列长度
aft_seq_length = 1      # 预测序列长度
var_names = ['water_u', 'water_temp', 'water_v', 'salinity']    # 选择的变量
num_levels = 40         # 使用的深度层数


custom_training_config = {
    'pre_seq_length': pre_seq_length,
    'aft_seq_length': aft_seq_length,
    'total_length': pre_seq_length + aft_seq_length,
    'batch_size': 1,
    'val_batch_size': 1,
    'epoch': 50,
    'lr': 0.0002,                                           # 初始学习率
    'metrics': ['mse', 'mae'],                              # 评估指标
    'ex_name': 'simvp_padding_daily_pre36',            # 实验名称，会在work_dirs下创建对应名称的工作目录
    'dataname': 'HYCOM',                                    # 数据集名称
    'in_shape': [pre_seq_length, 4*num_levels, 80, 120],    # 输入数据的形状 [时间, 通道, 高度, 宽度]
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'fp16': True,
}


custom_model_config = {
    # For MetaVP models, the most important hyperparameters are: 
    # N_S, N_T, hid_S, hid_T, model_type
    # Users can either using a config file or directly set these hyperparameters 
    # 'config_file': 'configs/custom/example_model.py',
    'method': 'SimVP',                   # 模型名称
    'sched': 'cosine',                   # 学习率调度方式 
    # Here, we directly set these parameters
    'model_type': 'gSTA',                # Translator类型
    'N_S': 6,                            # Encoder 和 Decoder 的层数
    'N_T': 4,                            # Translator的层数  
    'hid_S': 64*2,                       # Encoder 和 Decoder 的隐藏通道数    
    'hid_T': 256*2,                      # Translator的隐藏通道数
}

from openstl.api import BaseExperiment
from openstl.utils import create_parser, default_parser


if __name__ == '__main__':
    dataloader_train, dataloader_val, dataloader_test = \
    dataloader_ocean.load_data(batch_size=1,
                val_batch_size=1,
                test_batch_size=1,
                # data_root=r'D:\HYCOM\all_deps_years',
                data_root=r'/mnt/d/HYCOM/daily',
                num_workers=6,
                train_time=['2000', '2019'],                    # 训练集时间范围
                val_time=['2020', '2021'],                      # 验证集时间范围
                test_time=['2022', '2024'],                     # 测试集时间范围
                idx_in=range(-pre_seq_length+1, 1),             # 输入时间步索引
                idx_out=range(1, aft_seq_length+1),             # 输出时间步索引
                width_pad=3,height_pad=2,                       # 空间维度填充大小
                use_prefetcher=True, pin_memory=True, persistent_workers=True,  # 多线程时最好开启
                num_levels=num_levels, use_augment=True)
    
    # # 或者使用更安全的检测方式
    # if mp.get_start_method(allow_none=True) != 'spawn':
    #     mp.set_start_method('spawn', force=True)


    # checkpoint_path = "C:/Users/10335/Documents/code/research/ST_forecast/OpenSTL/work_dirs/simvp_padding_aug_all_deps/checkpoints/best-epoch=00-val_loss=0.053.ckpt"  # 替换为你的checkpoint路径
    # win_path = r"C:\Users\10335\work_dirs\simvp_padding_aug_all_deps_wsl_daily2\checkpoints\last.ckpt"
    # wsl_path = win_path.replace("\\", "/").replace("C:", "/mnt/c")
    # wsl_path = '/mnt/c/Users/10335/Documents/code/research/ST_forecast/OpenSTL/work_dirs/simvp_padding_aug_all_deps_wsl/checkpoints/best-epoch=01-val_loss=0.055.ckpt'
    # checkpoint_path = "/home/best.ckpt"
    # 🔑 使用Lightning的resume功能
    args = create_parser().parse_args([
        # '--ckpt_path', wsl_path,  # 直接传递checkpoint路径
    ])
    args.profiler = None   # 或 'advanced'
    config = args.__dict__
    
    # levels = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0,
    #                   20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0,
    #                   70.0, 80.0, 90.0, 100.0, 125.0, 150.0, 200.0,
    #                   250.0, 300.0, 350.0, 400.0, 500.0,
    #                   600.0, 700.0, 800.0, 900.0, 1000.0,
    #                   1250.0, 1500.0, 2000.0, 2500.0, 3000.0,
    #                   4000.0, 5000.0]

    # update the training config
    config.update(custom_training_config)
    # update the model config
    config.update(custom_model_config)
    # fulfill with default values
    default_values = default_parser()
    for attribute in default_values.keys():
        if config[attribute] is None:
            config[attribute] = default_values[attribute]

    exp = BaseExperiment(args, dataloaders=(dataloader_train, dataloader_val, dataloader_test), strategy='auto')

    print('>'*35 + ' training ' + '<'*35)
    exp.train()

    print('>'*35 + ' testing  ' + '<'*35)
    exp.test()
