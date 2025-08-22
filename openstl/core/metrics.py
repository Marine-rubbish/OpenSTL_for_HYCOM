import cv2
import numpy as np
import torch

try:
    import lpips
    from skimage.metrics import structural_similarity as cal_ssim
except:
    lpips = None
    cal_ssim = None


def rescale(x):
    return (x - x.max()) / (x.max() - x.min()) * 2 - 1

def _threshold(x, y, t):
    # 生成真实与预测的二值掩码（0/1 float32），并在含 NaN 的位置置 0
    t = np.greater_equal(x, t).astype(np.float32)
    p = np.greater_equal(y, t).astype(np.float32)
    is_nan = np.logical_or(np.isnan(x), np.isnan(y))
    t = np.where(is_nan, np.zeros_like(t, dtype=np.float32), t)
    p = np.where(is_nan, np.zeros_like(p, dtype=np.float32), p)
    return t, p

def MAE(pred, true, spatial_norm=False):
    if not spatial_norm:
        return np.mean(np.abs(pred-true), axis=(0, 1)).sum()
    else:
        norm = pred.shape[-1] * pred.shape[-2] * pred.shape[-3]
        return np.mean(np.abs(pred-true) / norm, axis=(0, 1)).sum()


def MSE(pred, true, spatial_norm=False):
    if not spatial_norm:
        return np.mean((pred-true)**2, axis=(0, 1)).sum()
    else:
        norm = pred.shape[-1] * pred.shape[-2] * pred.shape[-3]
        return np.mean((pred-true)**2 / norm, axis=(0, 1)).sum()


def RMSE(pred, true, spatial_norm=False):
    if not spatial_norm:
        return np.sqrt(np.mean((pred-true)**2, axis=(0, 1)).sum())
    else:
        norm = pred.shape[-1] * pred.shape[-2] * pred.shape[-3]
        return np.sqrt(np.mean((pred-true)**2 / norm, axis=(0, 1)).sum())


def PSNR(pred, true, min_max_norm=True):
    """Peak Signal-to-Noise Ratio.

    Ref: https://en.wikipedia.org/wiki/Peak_signal-to-noise_ratio
    """
    mse = np.mean((pred.astype(np.float32) - true.astype(np.float32))**2)
    if mse == 0:
        return float('inf')
    else:
        if min_max_norm:  # [0, 1] normalized by min and max
            return 20. * np.log10(1. / np.sqrt(mse))  # i.e., -10. * np.log10(mse)
        else:
            return 20. * np.log10(255. / np.sqrt(mse))  # [-1, 1] normalized by mean and std


def SNR(pred, true):
    """Signal-to-Noise Ratio.

    Ref: https://en.wikipedia.org/wiki/Signal-to-noise_ratio
    """
    signal = ((true)**2).mean()
    noise = ((true - pred)**2).mean()
    return 10. * np.log10(signal / noise)


def SSIM(pred, true, **kwargs):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = pred.astype(np.float64)
    img2 = true.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def POD(hits, misses, eps=1e-6):
    """
    probability_of_detection
    Inputs:
    Outputs:
        pod = hits / (hits + misses) averaged over the T channels
        
    """
    pod = (hits + eps) / (hits + misses + eps)
    return np.mean(pod)

def SUCR(hits, fas, eps=1e-6):
    """
    success_rate
    Inputs:
    Outputs:
        sucr = hits / (hits + false_alarms) averaged over the D channels
    """
    sucr = (hits + eps) / (hits + fas + eps)
    return np.mean(sucr)

def CSI(hits, fas, misses, eps=1e-6):
    """
    critical_success_index 
    Inputs:
    Outputs:
        csi = hits / (hits + false_alarms + misses) averaged over the D channels
    """
    csi = (hits + eps) / (hits + misses + fas + eps)
    return np.mean(csi)

def sevir_metrics(pred, true, threshold):
    """
    calcaulate t, p, hits, fas, misses
    Inputs:
    pred: [N, T, C, L, L]
    true: [N, T, C, L, L]
    threshold: float
    """
    pred = pred.transpose(1, 0, 2, 3, 4)
    true = true.transpose(1, 0, 2, 3, 4)
    hits, fas, misses = [], [], []
    for i in range(pred.shape[0]):
        t, p = _threshold(pred[i], true[i], threshold)
        hits.append(np.sum(t * p))
        fas.append(np.sum((1 - t) * p))
        misses.append(np.sum(t * (1 - p)))
    return np.array(hits), np.array(fas), np.array(misses)


class LPIPS(torch.nn.Module):
    """Learned Perceptual Image Patch Similarity, LPIPS.

    Modified from
    https://github.com/richzhang/PerceptualSimilarity/blob/master/lpips_2imgs.py
    """

    def __init__(self, net='alex', use_gpu=True):
        super().__init__()
        assert net in ['alex', 'squeeze', 'vgg']
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.loss_fn = lpips.LPIPS(net=net)
        if use_gpu:
            self.loss_fn.cuda()

    def forward(self, img1, img2):
        # Load images, which are min-max norm to [0, 1]
        img1 = lpips.im2tensor(img1 * 255)  # RGB image from [-1,1]
        img2 = lpips.im2tensor(img2 * 255)
        if self.use_gpu:
            img1, img2 = img1.cuda(), img2.cuda()
        return self.loss_fn.forward(img1, img2).squeeze().detach().cpu().numpy()
    
def _broadcast_mask(mask, target_shape):
    """Broadcast mask to target_shape (pred/true shape). Accepts mask of shape
    [N,T,H,W], [N,T,1,H,W], [N,T,C,H,W] or [H,W] etc.
    Returns boolean array with same shape as target_shape.
    """
    if mask is None:
        return None
    m = np.asarray(mask)
    # if mask has no channel dim but pred has, insert channel dim
    if m.ndim == len(target_shape) - 1:
        # assume missing channel dim at position 2
        m = np.expand_dims(m, 2)
    try:
        m_b = np.broadcast_to(m, target_shape)
    except Exception:
        # attempt to convert 2D HxW to full shape
        if m.ndim == 2:
            m2 = m[np.newaxis, np.newaxis, np.newaxis, ...]  # 1,1,1,H,W
            m_b = np.broadcast_to(m2, target_shape)
        else:
            raise
    return m_b.astype(bool)


def _valid_mask_for(pred, true, mask):
    """Return boolean mask of valid elements considering mask (if provided)
    and NaNs in pred/true. pred/true are numpy arrays.
    """
    pred = np.asarray(pred)
    true = np.asarray(true)
    finite = ~(np.isnan(pred) | np.isnan(true))
    if mask is None:
        return finite
    m = _broadcast_mask(mask, pred.shape)
    return finite & m


def masked_MAE(pred, true, mask=None, spatial_norm=False):
    pred = np.asarray(pred)
    true = np.asarray(true)
    diff = np.abs(pred - true)

    valid = _valid_mask_for(pred, true, mask)
    # sum over batch/time dims -> keep per-position
    sum_diff = np.sum(diff * valid, axis=(0, 1))
    count = np.sum(valid, axis=(0, 1))
    mean_per_pos = np.where(count > 0, sum_diff / count, 0.0)

    if not spatial_norm:
        return mean_per_pos.sum()
    else:
        norm = pred.shape[-1] * pred.shape[-2] * pred.shape[-3]
        return (mean_per_pos / norm).sum()


def masked_MSE(pred, true, mask=None, spatial_norm=False):
    pred = np.asarray(pred)
    true = np.asarray(true)
    diff2 = (pred - true) ** 2

    valid = _valid_mask_for(pred, true, mask)
    sum_diff2 = np.sum(diff2 * valid, axis=(0, 1))
    count = np.sum(valid, axis=(0, 1))
    mean_per_pos = np.where(count > 0, sum_diff2 / count, 0.0)

    if not spatial_norm:
        return mean_per_pos.sum()
    else:
        norm = pred.shape[-1] * pred.shape[-2] * pred.shape[-3]
        return (mean_per_pos / norm).sum()


def masked_RMSE(pred, true, mask=None, spatial_norm=False):
    mse_val = masked_MSE(pred, true, mask=mask, spatial_norm=spatial_norm)
    return np.sqrt(mse_val)


def masked_PSNR(pred, true, mask=None, min_max_norm=True):
    pred = np.asarray(pred)
    true = np.asarray(true)
    valid = _valid_mask_for(pred, true, mask)
    if np.sum(valid) == 0:
        return float('nan')
    mse = np.sum(((pred - true) ** 2) * valid) / np.sum(valid)
    if mse == 0:
        return float('inf')
    else:
        if min_max_norm:
            return 20.0 * np.log10(1.0 / np.sqrt(mse))
        else:
            return 20.0 * np.log10(255.0 / np.sqrt(mse))


def masked_SNR(pred, true, mask=None):
    pred = np.asarray(pred)
    true = np.asarray(true)
    valid = _valid_mask_for(pred, true, mask)
    if np.sum(valid) == 0:
        return float('nan')
    signal = np.sum((true ** 2) * valid) / np.sum(valid)
    noise = np.sum(((true - pred) ** 2) * valid) / np.sum(valid)
    if noise == 0:
        return float('inf')
    return 10.0 * np.log10(signal / noise)


def masked_SSIM(pred, true, mask=None):
    """Approximate masked SSIM by cropping each frame to mask bounding box
    and computing skimage.metrics.structural_similarity on the crop.
    If mask is None falls back to SSIM()."""
    if cal_ssim is None:
        raise RuntimeError("skimage.metrics.structural_similarity (cal_ssim) is not available")

    pred = np.asarray(pred)
    true = np.asarray(true)
    # pred/true shape expected [N, T, C, H, W]
    total = 0.0
    count = 0
    N, T = pred.shape[0], pred.shape[1]
    for b in range(N):
        for f in range(T):
            p_img = pred[b, f].swapaxes(0, 2)  # to H,W,C
            t_img = true[b, f].swapaxes(0, 2)
            if mask is None:
                total += cal_ssim(p_img, t_img, multichannel=True)
                count += 1
                continue
            # get 2D mask for this frame
            m = np.asarray(mask)
            if m.ndim == 5:
                m2 = m[b, f].any(axis=0) if m.shape[2] > 1 else m[b, f, 0]
            elif m.ndim == 4:
                m2 = m[b, f]
            elif m.ndim == 2:
                m2 = m
            else:
                # try broadcast
                m_b = _broadcast_mask(m, pred.shape)
                m2 = m_b[b, f].any(axis=0) if m_b.shape[2] > 1 else m_b[b, f, 0]
            if not np.any(m2):
                continue
            # crop to bbox of mask to speed up and focus computation
            ys, xs = np.where(m2)
            y0, y1 = ys.min(), ys.max() + 1
            x0, x1 = xs.min(), xs.max() + 1
            p_crop = p_img[y0:y1, x0:x1]
            t_crop = t_img[y0:y1, x0:x1]
            if p_crop.size == 0:
                continue
            total += cal_ssim(p_crop, t_crop, multichannel=True)
            count += 1
    return total / count if count > 0 else float('nan')


def metric(pred, true, mean=None, std=None, metrics=['mae', 'mse'],
           clip_range=[0, 1], channel_names=None,
           spatial_norm=False, return_log=True, threshold=74.0):
    """The evaluation function to output metrics.

    Args:
        pred (tensor): The prediction values of output prediction.
        true (tensor): The prediction values of output prediction.
        mean (tensor): The mean of the preprocessed video data.
        std (tensor): The std of the preprocessed video data.
        metric (str | list[str]): Metrics to be evaluated.
        clip_range (list): Range of prediction to prevent overflow.
        channel_names (list | None): The name of different channels.
        spatial_norm (bool): Weather to normalize the metric by HxW.
        return_log (bool): Whether to return the log string.

    Returns:
        dict: evaluation results
    """
    if mean is not None and std is not None:
        pred = pred * std + mean
        true = true * std + mean
    eval_res = {}
    eval_log = ""
    allowed_metrics = ['mae', 'mse', 'rmse', 'ssim', 'psnr', 'snr', 'lpips', 'pod', 'sucr', 'csi']
    invalid_metrics = set(metrics) - set(allowed_metrics)
    if len(invalid_metrics) != 0:
        raise ValueError(f'metric {invalid_metrics} is not supported.')
    if isinstance(channel_names, list):
        assert pred.shape[2] % len(channel_names) == 0 and len(channel_names) > 1
        c_group = len(channel_names)
        c_width = pred.shape[2] // c_group
    else:
        channel_names, c_group, c_width = None, None, None

    if 'mse' in metrics:
        if channel_names is None:
            eval_res['mse'] = MSE(pred, true, spatial_norm)
        else:
            mse_sum = 0.
            for i, c_name in enumerate(channel_names):
                eval_res[f'mse_{str(c_name)}'] = MSE(pred[:, :, i*c_width: (i+1)*c_width, ...],
                                                     true[:, :, i*c_width: (i+1)*c_width, ...], spatial_norm)
                mse_sum += eval_res[f'mse_{str(c_name)}']
            eval_res['mse'] = mse_sum / c_group

    if 'mae' in metrics:
        if channel_names is None:
            eval_res['mae'] = MAE(pred, true, spatial_norm)
        else:
            mae_sum = 0.
            for i, c_name in enumerate(channel_names):
                eval_res[f'mae_{str(c_name)}'] = MAE(pred[:, :, i*c_width: (i+1)*c_width, ...],
                                                     true[:, :, i*c_width: (i+1)*c_width, ...], spatial_norm)
                mae_sum += eval_res[f'mae_{str(c_name)}']
            eval_res['mae'] = mae_sum / c_group

    if 'rmse' in metrics:
        if channel_names is None:
            eval_res['rmse'] = RMSE(pred, true, spatial_norm)
        else:
            rmse_sum = 0.
            for i, c_name in enumerate(channel_names):
                eval_res[f'rmse_{str(c_name)}'] = RMSE(pred[:, :, i*c_width: (i+1)*c_width, ...],
                                                       true[:, :, i*c_width: (i+1)*c_width, ...], spatial_norm)
                rmse_sum += eval_res[f'rmse_{str(c_name)}']
            eval_res['rmse'] = rmse_sum / c_group

    if 'pod' in metrics:
        hits, fas, misses = sevir_metrics(pred, true, threshold)
        eval_res['pod'] = POD(hits, misses)
        eval_res['sucr'] = SUCR(hits, fas)
        eval_res['csi'] = CSI(hits, fas, misses) 
        
    pred = np.maximum(pred, clip_range[0])
    pred = np.minimum(pred, clip_range[1])
    if 'ssim' in metrics:
        ssim = 0
        for b in range(pred.shape[0]):
            for f in range(pred.shape[1]):
                ssim += cal_ssim(pred[b, f].swapaxes(0, 2),
                                 true[b, f].swapaxes(0, 2), multichannel=True)
        eval_res['ssim'] = ssim / (pred.shape[0] * pred.shape[1])

    if 'psnr' in metrics:
        psnr = 0
        for b in range(pred.shape[0]):
            for f in range(pred.shape[1]):
                psnr += PSNR(pred[b, f], true[b, f])
        eval_res['psnr'] = psnr / (pred.shape[0] * pred.shape[1])

    if 'snr' in metrics:
        snr = 0
        for b in range(pred.shape[0]):
            for f in range(pred.shape[1]):
                snr += SNR(pred[b, f], true[b, f])
        eval_res['snr'] = snr / (pred.shape[0] * pred.shape[1])

    if 'lpips' in metrics:
        lpips = 0
        cal_lpips = LPIPS(net='alex', use_gpu=False)
        pred = pred.transpose(0, 1, 3, 4, 2)
        true = true.transpose(0, 1, 3, 4, 2)
        for b in range(pred.shape[0]):
            for f in range(pred.shape[1]):
                lpips += cal_lpips(pred[b, f], true[b, f])
        eval_res['lpips'] = lpips / (pred.shape[0] * pred.shape[1])

    if return_log:
        for k, v in eval_res.items():
            eval_str = f"{k}:{v}" if len(eval_log) == 0 else f", {k}:{v}"
            eval_log += eval_str

    return eval_res, eval_log
