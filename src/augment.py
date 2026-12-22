import numpy as np

def augment_batch_nchw(
        x: np.ndarray,
        rng: np.random.Generator | None = None,
        max_shift: int = 2,
        max_rot_deg: float = 15.0,
        scale_range: tuple[float, float] = (0.88, 1.12),
        brightness_jitter: float = 0.25,
        contrast_jitter: float = 0.25,
        p_affine: float = 0.85,
        p_color: float = 0.85,
) -> np.ndarray:
    """Fast vectorised affine (rotation + zoom + translation) + photometric jitter."""
    out = x.copy()
    n, c, h, w = out.shape
    rng = rng if rng is not None else np.random.default_rng()

    if p_affine > 0.0:
        apply_aff = rng.random(n) < p_affine
        if np.any(apply_aff):
            idx = np.where(apply_aff)[0]
            m = idx.shape[0]

            angles = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg, m))
            scales = rng.uniform(scale_range[0], scale_range[1], m)
            tx = rng.uniform(-max_shift, max_shift, m)
            ty = rng.uniform(-max_shift, max_shift, m)

            cos_a = (np.cos(angles) / scales)[:, None, None]
            sin_a = (np.sin(angles) / scales)[:, None, None]

            cy, cx = (h - 1) / 2, (w - 1) / 2
            yy, xx = np.meshgrid(
                np.arange(h, dtype=np.float32),
                np.arange(w, dtype=np.float32),
                indexing='ij'
            )
            dy = yy[None, :, :] - cy - ty[:, None, None]
            dx = xx[None, :, :] - cx - tx[:, None, None]

            src_x = np.clip(cos_a * dx + sin_a * dy + cx, 0.0, w - 1.0001)
            src_y = np.clip(-sin_a * dx + cos_a * dy + cy, 0.0, h - 1.0001)

            x0 = np.floor(src_x).astype(np.int32)
            y0 = np.floor(src_y).astype(np.int32)
            x1, y1 = x0 + 1, y0 + 1

            wx = (src_x - x0)[:, None, :, :].astype(out.dtype)
            wy = (src_y - y0)[:, None, :, :].astype(out.dtype)

            b_idx = idx[:, None, None, None]
            c_idx = np.arange(c)[None, :, None, None]

            ia = out[b_idx, c_idx, y0[:, None, :, :], x0[:, None, :, :]]
            ib = out[b_idx, c_idx, y0[:, None, :, :], x1[:, None, :, :]]
            ic = out[b_idx, c_idx, y1[:, None, :, :], x0[:, None, :, :]]
            id_ = out[b_idx, c_idx, y1[:, None, :, :], x1[:, None, :, :]]

            out[idx] = (
                ia * (1.0 - wx) * (1.0 - wy)
                + ib * wx * (1.0 - wy)
                + ic * (1.0 - wx) * wy
                + id_ * wx * wy
            )

    if p_color > 0.0:
        apply_col = rng.random(n) < p_color
        if np.any(apply_col):
            idx = np.where(apply_col)[0]
            m = idx.shape[0]
            alpha = rng.uniform(1.0 - contrast_jitter, 1.0 + contrast_jitter, size=(m, 1, 1, 1)).astype(out.dtype)
            beta = rng.uniform(-brightness_jitter, brightness_jitter, size=(m, 1, 1, 1)).astype(out.dtype)
            mean = np.mean(out[idx], axis=(2,3), keepdims=True)
            out[idx] = (out[idx] - mean) * alpha + mean + beta

    return out