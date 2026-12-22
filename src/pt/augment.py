import numpy as np
import torch
import torch.nn.functional as F


def gpu_augment_batch(x: torch.Tensor, strong: bool = False) -> torch.Tensor:
    """Vectorised affine warps + photometric jitter + optional random erasing on (B, 3, H, W) in [0, 1]."""
    b, _, h, w = x.shape
    device, dtype = x.device, x.dtype

    max_deg = 15.0 if strong else 10.0
    max_shift = 0.12 if strong else 0.08
    scale_lo, scale_hi = (0.82, 1.18) if strong else (0.88, 1.12)
    max_shear = 0.14 if strong else 0.08

    angles = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * (max_deg * np.pi / 180.0)
    scales = torch.rand(b, device=device, dtype=dtype) * (scale_hi - scale_lo) + scale_lo
    shear_x = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * max_shear
    shear_y = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * max_shear
    tx = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * max_shift
    ty = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * max_shift

    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales

    theta = torch.zeros((b, 2, 3), device=device, dtype=dtype)
    theta[:, 0, 0] = cos_a + shear_x * sin_a
    theta[:, 0, 1] = -sin_a + shear_x * cos_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a + shear_y * cos_a
    theta[:, 1, 1] = cos_a - shear_y * sin_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, list(x.size()), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Photometric jitter
    cj = 0.35 if strong else 0.25
    bright = 1.0 + (torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * cj
    contrast = 1.0 + (torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * cj
    sat = 1.0 + (torch.rand((b, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * (0.25 if strong else 0.15)

    out = out * bright
    mean_sp = out.mean(dim=(2, 3), keepdim=True)
    out = (out - mean_sp) * contrast + mean_sp
    gray = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
    out = torch.clamp((out - gray) * sat + gray, 0.0, 1.0)

    # Optional random erasing
    if strong:
        erase_mask = torch.rand(b, device=device) < 0.25
        if erase_mask.any():
            idx = torch.where(erase_mask)[0]
            m = idx.numel()
            eh = torch.randint(3, 9, (m,), device=device)
            ew = torch.randint(3, 9, (m,), device=device)
            y0 = torch.randint(0, h - 8, (m,), device=device)
            x0 = torch.randint(0, w - 8, (m,), device=device)
            yy = torch.arange(h, device=device)[None, :, None]
            xx = torch.arange(w, device=device)[None, None, :]
            box = (
                (yy >= y0[:, None, None])
                & (yy < (y0 + eh)[:, None, None])
                & (xx >= x0[:, None, None])
                & (xx < (x0 + ew)[:, None, None])
            ).unsqueeze(1)
            fill = out[idx].mean(dim=(2, 3), keepdim=True)
            out[idx] = torch.where(box, fill, out[idx])

    return out
