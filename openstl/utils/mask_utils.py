import threading
import torch
import torch.nn.functional as F
from torch import nn
from typing import Optional, List

import os
import matplotlib.pyplot as plt
import numpy as np

# Helper to save mask images
def _save_mask_image(mask: torch.Tensor, layer_name: str, step: int, save_dir: str):
    """
    mask: Tensor with shape (B,1,H,W) or (B,H,W) or (H,W)
    Save first sample (and first channel) as a grayscale png.
    """
    if mask is None:
        return
    os.makedirs(save_dir, exist_ok=True)
    m = mask.detach().cpu()
    if m.ndim == 4:
        img = m[0, 0].numpy()
    elif m.ndim == 3:
        img = m[0].numpy()
    elif m.ndim == 2:
        img = m.numpy()
    else:
        # try collapse channels
        img = m[0].sum(0).numpy()
    # normalize to [0,255]
    mi, ma = img.min(), img.max()
    if ma - mi > 0:
        img_norm = (img - mi) / (ma - mi)
    else:
        img_norm = img * 0.0
    img_uint8 = (img_norm * 255).astype(np.uint8)
    fname = f"{layer_name}_step{step:04d}.png"
    plt.imsave(os.path.join(save_dir, fname), img_uint8, cmap='gray', vmin=0, vmax=255)

class MaskContext:
    _local = threading.local()

    @classmethod
    def set_mask(cls, mask):
        # mask: Tensor or None, expected shape (B,1,H,W) or broadcastable
        cls._local.mask = mask

    @classmethod
    def get_mask(cls):
        return getattr(cls._local, 'mask', None)

    @classmethod
    def clear(cls):
        cls._local.mask = None

def _conv_mask_from_input(mask_in: torch.Tensor, conv: nn.Conv2d):
    if mask_in is None:
        return None
    # ensure float, shape (B,1,H,W)
    m = mask_in.float()
    kH, kW = conv.kernel_size
    device = m.device
    kernel = torch.ones(1, 1, kH, kW, device=device, dtype=m.dtype)
    # use same stride/pad/dilation as conv; groups ignored for mask conv
    conv_mask = F.conv2d(m, kernel, bias=None, stride=conv.stride,
                         padding=conv.padding, dilation=conv.dilation)
    return (conv_mask > 0).to(dtype=m.dtype)

def attach_mask_hooks(model: nn.Module):
    """
    Attach pre/post hooks to every nn.Conv2d under model.
    After calling this, set initial mask via MaskContext.set_mask(mask)
    before model(x) to enable propagation.
    """
    def pre_hook(module, inputs):
        # inputs is tuple; modify input tensor if mask exists
        mask = MaskContext.get_mask()
        if mask is None:
            return None
        x = inputs[0]
        # broadcast mask to input channels if needed
        if mask.shape != x.shape:
            mask_b = mask.expand(-1, x.shape[1], -1, -1)
        else:
            mask_b = mask
        return (x * mask_b, ) + inputs[1:]

    def post_hook(module, inputs, output):
        # compute output mask from previous mask and module params
        mask_in = MaskContext.get_mask()
        mask_out = _conv_mask_from_input(mask_in, module)
        if mask_out is not None:
            # ensure broadcast to output channels
            out = output
            if mask_out.shape != out.shape:
                mask_b = mask_out.expand(-1, out.shape[1], -1, -1)
            else:
                mask_b = mask_out
            out = out * mask_b
            # set new mask for downstream convs
            MaskContext.set_mask(mask_out)
            return out
        return None

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            try:
                m.register_forward_pre_hook(pre_hook, with_kwargs=False)
                m.register_forward_hook(post_hook, with_kwargs=False)
            except Exception:
                pass
    return model

# 新增：mask 对齐与 hook 注册工具
def _align_mask_to_tensor(tensor: torch.Tensor, mask: torch.Tensor) -> Optional[torch.Tensor]:
    """
    尝试把 mask(B, N, C, H, W) reshape / broadcast 成与 tensor(shape ... e.g. (B*N,C,H,W) or (B,T*C,H,W)) 匹配。
    若无法匹配返回 None。
    """
    if mask is None:
        return None
    if mask.ndim != 5:
        return None
    B, N, C_m, H_m, W_m = mask.shape
    t = tensor
    if t.ndim != 4:
        return None
    b_t, c_t, h_t, w_t = t.shape
    # 快速检查空间是否一致
    if (h_t != H_m) or (w_t != W_m):
        return None
    # case 1: batch == B*N and channels == C
    if b_t == B * N and c_t == C_m:
        return mask.reshape(B * N, C_m, H_m, W_m)
    # case 2: batch == B and channels == N*C (例如 MidMetaNet 中 B, T*C, H, W)
    if b_t == B and c_t == N * C_m:
        return mask.reshape(B, N * C_m, H_m, W_m)
    # case 3: batch == B and channels == C (maybe mask has N==1)
    if b_t == B and c_t == C_m and N == 1:
        return mask.reshape(B, C_m, H_m, W_m)
    # fallback: try to broadcast first dims if possible
    try:
        m = mask.reshape(B * N, C_m, H_m, W_m)
        if m.shape[0] == b_t and m.shape[1] == c_t:
            return m
    except Exception:
        pass
    return None

def _register_mask_hooks(model: nn.Module, mask: torch.Tensor,
                     visualize: bool = False,
                     save_dir: Optional[str] = r'C:\Users\10335\Documents\code\research\ST_forecast\SimVP_metrics\img\hooks') -> List[torch.utils.hooks.RemovableHandle]:
    """
    在 model 的所有 nn.Conv2d 上注册 pre/post hooks，用 mask 做输入屏蔽并计算输出 mask。
    返回 handles 列表，调用方需在完成后 remove() 它们。
    """
    handles = []
    device = mask.device if isinstance(mask, torch.Tensor) else None
    # enable visualize if save_dir provided or env var set
    if save_dir is None:
        env_dir = os.environ.get("MASK_VIS_DIR", None)
        if env_dir:
            save_dir = env_dir
            visualize = True

    # per-module step counter stored on module to avoid global state
    for m in model.modules():
        if not isinstance(m, nn.Conv2d):
            continue
        
        # capture conv params
        kH, kW = m.kernel_size
        stride = m.stride
        padding = m.padding
        dilation = m.dilation

        def make_pre_hook(conv_mod, kH=kH, kW=kW, stride=stride, padding=padding, dilation=dilation):
            def pre_hook(module, inputs):
                x = inputs[0]
                aligned = _align_mask_to_tensor(x, mask)
                if aligned is None:
                    return None  # 不修改输入
                aligned = aligned.to(dtype=x.dtype, device=x.device)
                x = x * aligned
                # 可视化输入 mask（first sample）在该层
                if visualize and save_dir is not None:
                    step = getattr(module, "_mask_vis_step", 0)
                    try:
                        # aligned shape may be (B*,C,H,W) or (B,C,H,W)
                        # convert to single-channel mask for saving
                        m_img = (aligned.sum(dim=1, keepdim=True) > 0).float()
                        _save_mask_image(m_img, f"{module._get_name()}_in", step, save_dir)
                    except Exception:
                        pass
                    module._mask_vis_step = step + 1
                # 返回修改后的 inputs 元组（必须返回）
                return (x,) + inputs[1:]
            return pre_hook
 
        # 后置 hook：根据输入 mask 计算输出 mask 并再乘到输出上
        def make_post_hook(conv_mod, kH=kH, kW=kW, stride=stride, padding=padding, dilation=dilation):
            def post_hook(module, inputs, output):
                x = inputs[0]
                aligned = _align_mask_to_tensor(x, mask)
                if aligned is None:
                    return output
                # 计算单通道覆盖 map（把所有输入通道 OR）
                # aligned 形状 (B*, C_in, H, W)
                mask_in = (aligned.sum(dim=1, keepdim=True) > 0).to(dtype=output.dtype)
                # 用 ones kernel 做卷积以模拟卷积对覆盖区域的扩展（与 conv 的 stride/padding 保持一致）
                ones_kernel = torch.ones(1, 1, kH, kW, device=mask_in.device, dtype=mask_in.dtype)
                # 注意 stride/padding 可能是 tuple
                out_mask = F.conv2d(mask_in, ones_kernel, bias=None, stride=stride, padding=padding, dilation=dilation)
                out_mask = (out_mask > 0).to(dtype=output.dtype)
                # 可视化输出 mask（first sample）
                if visualize and save_dir is not None:
                    step = getattr(module, "_mask_vis_step", 0)
                    try:
                        _save_mask_image(out_mask, f"{module._get_name()}_out", step, save_dir)
                    except Exception:
                        pass
                    module._mask_vis_step = step + 1
                    # 将 out_mask 扩展到 output 的通道数
                    if output.ndim == 4:
                        b_o, c_o, h_o, w_o = output.shape
                        out_mask_exp = out_mask.expand(b_o, c_o, h_o, w_o)
                        return output * out_mask_exp
                    elif output.ndim == 5:
                        # 若某些模块输出(B, T, C, H, W) 直接广播通道维
                        b_o, t_o, c_o, h_o, w_o = output.shape
                        out_mask_exp = out_mask.unsqueeze(1).expand(b_o, t_o, c_o, h_o, w_o)
                        return output * out_mask_exp
                    else:
                        return output * out_mask
            return post_hook

        h1 = m.register_forward_pre_hook(make_pre_hook(m))
        h2 = m.register_forward_hook(make_post_hook(m))
        handles.extend([h1, h2])

    return handles