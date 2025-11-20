# 快速启动训练

## 1. 环境准备

推荐在wsl下用多线程并行训练，请参考[环境配置](./docs/en/install.md)完成环境搭建。

## 2. 数据准备

需准备好训练、验证、测试数据集，放置在同一个目录下。数据集可以从[数据集下载](https://k35y-my.sharepoint.com/:f:/g/personal/vv_x8s6_onmicrosoft_com/Eik9UQKlb6xIqaO-pRvEFQoBESVe1XulaiUv5VZh_jDZbA?e=9rCUDF)网址获取。

## 3. 框架原理介绍
<details open>
<summary>代码结构</summary>

- `openstl/api` 包含实验运行器。
- `openstl/core` 包含核心训练插件和指标。
- `openstl/datasets` 包含数据集和数据加载器。
- `openstl/methods/` 包含各种训练方法。
- `openstl/models/` 包含各种训练方法对应的网络架构。
- `openstl/modules/` 包含网络模块和层。
- `tools/` 包含可执行的python文件`tools/train.py`和`tools/test.py`，以及用于训练、验证和测试管道的可能参数。
- `/examples` 包含各种训练方法的示例配置文件。

</details>

## 4. 开始训练
