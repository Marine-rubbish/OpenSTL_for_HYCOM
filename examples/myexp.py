import torch
from torch.utils.data import Dataset
import openstl.datasets.dataloader_ocean as dataloader_ocean
import multiprocessing as mp

pre_seq_length = 24
aft_seq_length = 1
step, levels = 1, 0
var_name = ['water_u', 'water_temp', 'water_v', 'salinity']

custom_training_config = {
    'pre_seq_length': pre_seq_length,
    'aft_seq_length': aft_seq_length,
    'total_length': pre_seq_length + aft_seq_length,
    'batch_size': 1,
    'val_batch_size': 1,
    'epoch': 50,
    'lr': 0.0001,   
    'metrics': ['mse', 'mae'],
    'ex_name': 'custom_exp',
    'dataname': 'custom',
    'in_shape': [pre_seq_length, 4, 76, 114],
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

custom_model_config = {
    # For MetaVP models, the most important hyperparameters are: 
    # N_S, N_T, hid_S, hid_T, model_type
    'method': 'SimVP',
    # Users can either using a config file or directly set these hyperparameters 
    # 'config_file': 'configs/custom/example_model.py',
    
    # Here, we directly set these parameters
    'model_type': 'gSTA',
    'N_S': 2,
    'N_T': 4,
    'hid_S': 64,
    'hid_T': 256
}

from openstl.api import BaseExperiment
from openstl.utils import create_parser, default_parser

if __name__ == '__main__':
    dataloader_train, dataloader_val, dataloader_test = \
    dataloader_ocean.load_data(batch_size=4,
            val_batch_size=1,
            test_batch_size=1,
            data_root='E:/HYCOM/merged_3hr_hycom_2000_2024',
            num_workers=0, var_name=var_name,
            train_time=['2000', '2019'],
            val_time=['2020', '2021'],
            test_time=['2022', '2024'],
            idx_in=range(-pre_seq_length+1, 1),  # [-2, -1, 0]
            idx_out=range(1, aft_seq_length+1),  # [1]
            step=step, levels=levels, use_augment=True)
    
    # 或者使用更安全的检测方式
    if mp.get_start_method(allow_none=True) != 'spawn':
        mp.set_start_method('spawn', force=True)
    
    args = create_parser().parse_args([])
    config = args.__dict__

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