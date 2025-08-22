# learn_simvp

## 0. 前置知识

分组卷积（通过`Conv2d` 中的 `group` 参数实现）：
+ 工作方式：输入通道和输出通道被平均分成 groups 个组。第 i 组的输入通道只连接到第 i 组的输出通道。卷积在这些组内独立并行地进行。
+ 约束：in_channels 和 out_channels 都必须能被 groups 的数量整除。
+ 权重形状：(out_channels, in_channels / groups, kH, kW)。


