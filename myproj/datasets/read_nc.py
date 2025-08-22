import xarray as xr
import matplotlib.pyplot as plt

if __name__ == "__main__":
    # Example usage
    file_path = "./OpenSTL/myproj/data/merged_data.nc"
    ds = xr.open_dataset(file_path)
    # print(ds)
    
    print(type(ds.variables["dens"]))
    
    # Accessing a specific variable
    # 取出 DataArray
    dens = ds.variables["dens"][:]   # shape (812,40,151,114)
    u    = ds.variables["u"][:]
    v    = ds.variables["v"][:]
    time = ds.variables["time"][:]

    # 如果要拿到 numpy 数组
    dens_arr = dens.values   # shape (812,40,151,114)
    time_arr = time.values   # shape (812,)
    print(dens_arr.shape, time_arr.shape)
    
    ds.close()  # 关闭数据集