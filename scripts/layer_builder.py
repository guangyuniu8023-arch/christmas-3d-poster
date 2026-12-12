#!/usr/bin/env python3
"""Pixel-locked foreground RGBA layer extraction, subject-aware vertical framing,
and multi-scale background synthesis (+ optional Seedream background lock)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False


class LayerError(ValueError):
    def __init__(self, code: str, message: str, remedy: str = "", details: dict | None = None):
        self.code = code
        self.message = message
        self.remedy = remedy
        self.details = details or {}
        super().__init__(f"{code}: {message}" + (f" {remedy}" if remedy else ""))


def load_exif_rgb(path: Path) -> Image.Image:
    try:
        im = Image.open(path)
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")
    except Exception as exc:
        raise LayerError("INVALID_SOURCE_IMAGE", f"Cannot read source image: {exc}", "Check the uploaded sandbox path.") from exc


def parse_cutout_alpha(mask_path: Path, expected_size: tuple[int, int]) -> np.ndarray:
    """Read grayscale mask or transparent RGBA PNG from subject_cutout into uint8 alpha [H, W]."""
    try:
        raw = Image.open(mask_path)
        raw = ImageOps.exif_transpose(raw)
    except Exception as exc:
        raise LayerError("INVALID_MASK_IMAGE", f"Cannot read cutout mask: {exc}", "Re-export mask with subject_cutout.") from exc

    if raw.size != expected_size:
        raise LayerError(
            "MASK_SIZE_MISMATCH",
            f"Mask size {list(raw.size)} does not match source image size {list(expected_size)}.",
            "Export mask or transparent PNG at the exact original canvas size without cropping or resizing.",
            {"source_size": list(expected_size), "mask_size": list(raw.size)},
        )

    if raw.mode in ("L", "1"):
        alpha = np.array(raw.convert("L"), dtype=np.uint8)
    elif raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info):
        rgba = raw.convert("RGBA")
        arr = np.array(rgba, dtype=np.uint8)
        a_chan = arr[:, :, 3]
        if int(a_chan.min()) < 250 and int(a_chan.max()) > 5:
            alpha = a_chan
        else:
            # Opaque grayscale saved as RGBA
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            if np.array_equal(r, g) and np.array_equal(g, b):
                alpha = r
            else:
                raise LayerError(
                    "OPAQUE_COLOR_MASK",
                    "Cutout image is completely opaque color without an alpha channel or grayscale mask.",
                    "Pass the transparent PNG or grayscale mask returned by subject_cutout.",
                )
    else:
        rgb = np.array(raw.convert("RGB"), dtype=np.uint8)
        if np.max(np.abs(rgb[:, :, 0].astype(int) - rgb[:, :, 1].astype(int))) <= 3 and np.max(
            np.abs(rgb[:, :, 1].astype(int) - rgb[:, :, 2].astype(int))
        ) <= 3:
            alpha = rgb[:, :, 0]
        else:
            raise LayerError(
                "OPAQUE_COLOR_MASK",
                "Mask file is a color image without transparency.",
                "Use subject_cutout to produce a transparent PNG or grayscale mask.",
            )

    fg_ratio = float((alpha > 20).mean())
    if fg_ratio < 0.003:
        raise LayerError("EMPTY_MASK", "Cutout mask contains almost no foreground pixels (<0.3%).", "Re-run subject_cutout on the target subject.")
    if fg_ratio > 0.985:
        raise LayerError("FULL_WHITE_MASK", "Cutout mask covers >98.5% of the entire canvas.", "Select only the foreground subject, not the whole image.")

    # Gentle anti-aliased edge polish (preserves hair & product silhouette while removing 1px stair-steps)
    a_img = Image.fromarray(alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=0.65))
    return np.array(a_img, dtype=np.uint8)


def detect_solid_border_crop(rgb_arr: np.ndarray, alphas: list[np.ndarray], tol: float = 9.0) -> tuple[int, int, int, int] | None:
    """Optionally trim pure solid letterbox bars without touching any foreground mask pixel."""
    h, w, _ = rgb_arr.shape
    if h < 160 or w < 160:
        return None
    union_fg = np.zeros((h, w), dtype=bool)
    for a in alphas:
        union_fg |= (a > 16)

    top = 0
    while top < h // 10 and float(rgb_arr[top].astype(np.float32).std()) < tol and not union_fg[top].any():
        top += 1
    bottom = h - 1
    while bottom > h - h // 10 and float(rgb_arr[bottom].astype(np.float32).std()) < tol and not union_fg[bottom].any():
        bottom -= 1
    left = 0
    while left < w // 10 and float(rgb_arr[:, left].astype(np.float32).std()) < tol and not union_fg[:, left].any():
        left += 1
    right = w - 1
    while right > w - w // 10 and float(rgb_arr[:, right].astype(np.float32).std()) < tol and not union_fg[:, right].any():
        right -= 1

    if (top > 4 or left > 4 or bottom < h - 5 or right < w - 5) and (right - left > w * 0.72) and (bottom - top > h * 0.72):
        return (left, top, right + 1, bottom + 1)
    return None


def _pyramid_harmonic_inpaint(rgb: np.ndarray, hole_mask: np.ndarray) -> np.ndarray:
    """Pure NumPy + Pillow multi-scale pull-push harmonic diffusion fill for masked holes."""
    h, w, _ = rgb.shape
    valid = (~hole_mask).astype(np.float32)[:, :, None]
    premult = rgb.astype(np.float32) * valid

    levels: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]] = []
    cur_p = premult
    cur_v = valid
    cur_w, cur_h = w, h

    for _ in range(7):
        levels.append((cur_p, cur_v, (cur_w, cur_h)))
        nw, nh = max(4, cur_w // 2), max(4, cur_h // 2)
        if nw == cur_w and nh == cur_h:
            break
        p_small = np.stack(
            [
                np.array(Image.fromarray(cur_p[:, :, c]).resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32)
                for c in range(3)
            ],
            axis=2,
        )
        v_small = np.array(
            Image.fromarray(cur_v[:, :, 0]).resize((nw, nh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )[:, :, None]
        cur_p, cur_v, cur_w, cur_h = p_small, v_small, nw, nh

    # Coarsest fill using global weighted mean for any remaining zeros
    coarse_p, coarse_v, _ = levels[-1]
    denom = float(coarse_v.sum())
    mean_color = (coarse_p.sum(axis=(0, 1)) / denom) if denom > 1e-3 else np.array([28.0, 32.0, 42.0], dtype=np.float32)
    filled = np.where(coarse_v > 1e-3, coarse_p / np.maximum(coarse_v, 1e-4), mean_color[None, None, :])

    # Push up from coarse to fine with smooth Gaussian relaxation inside the hole
    for idx in range(len(levels) - 2, -1, -1):
        p_lvl, v_lvl, (tw, th) = levels[idx]
        up = np.stack(
            [
                np.array(Image.fromarray(filled[:, :, c]).resize((tw, th), Image.Resampling.BICUBIC), dtype=np.float32)
                for c in range(3)
            ],
            axis=2,
        )
        known = p_lvl / np.maximum(v_lvl, 1e-4)
        w_blend = np.clip(v_lvl * 1.25, 0.0, 1.0)
        merged = known * w_blend + up * (1.0 - w_blend)
        # 2 relaxation passes inside hole
        for _ in range(2):
            blurred = np.stack(
                [
                    np.array(
                        Image.fromarray(np.clip(merged[:, :, c], 0, 255).astype(np.uint8)).filter(
                            ImageFilter.GaussianBlur(radius=max(2, min(tw, th) // 64))
                        ),
                        dtype=np.float32,
                    )
                    for c in range(3)
                ],
                axis=2,
            )
            merged = known * w_blend + blurred * (1.0 - w_blend)
        filled = merged

    return np.clip(filled, 0, 255).astype(np.uint8)


def _tri_fold(dist_arr: np.ndarray, span_arr: np.ndarray) -> np.ndarray:
    """Continuous C0 triangle-wave mirror fold in [0, span-1] so texture continuation never has a wrap seam."""
    sp = np.maximum(2, span_arr)
    period = 2 * (sp - 1)
    m = dist_arr % np.maximum(1, period)
    return np.where(m < sp, m, period - m)


def _inject_boundary_microtexture(
    rgb_arr: np.ndarray,
    smooth_base: np.ndarray,
    hole_bool: np.ndarray,
    ring_mask: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Continue real surrounding 2D medium+fine texture across the 0..70px parallax reveal strip so L1 never looks smudged."""
    h, w, _ = rgb_arr.shape
    blur_rad = max(16, int(round(min(h, w) * 0.028)))
    # Compute low-pass on prelim_clean (subject already replaced by smooth_base) so dark hair/clothes NEVER bleed across edges!
    prelim_clean = np.where(hole_bool[:, :, None], smooth_base, rgb_arr)
    low_rgb = np.array(
        Image.fromarray(prelim_clean, mode="RGB").filter(ImageFilter.GaussianBlur(radius=blur_rad)),
        dtype=np.float32,
    )
    detail = prelim_clean.astype(np.float32) - low_rgb
    struct_dev = float(np.mean(np.abs(detail)[ring_mask])) if ring_mask.any() else 4.0
    complexity = float(np.clip((struct_dev - 4.5) / 16.5, 0.0, 1.0))
    detail[hole_bool] = 0.0

    # On silky studio walls (complexity ~ 0), keep texture injection near-zero so gradients stay pristine
    amp_scale = 0.15 + 0.85 * complexity
    if amp_scale <= 0.18:
        return smooth_base, round(complexity, 3)

    cloned_detail = np.zeros_like(detail)
    band_limit = max(32, int(round(w * 0.17)))
    safe_step = max(3, int(round(min(h, w) * 0.004)))
    y_idx_arr = np.arange(h, dtype=np.float32)
    y_jit_l_all = np.clip(np.round(y_idx_arr + 6.0 * np.sin(y_idx_arr * 0.057)).astype(np.int32), 0, h - 1)
    y_jit_r_all = np.clip(np.round(y_idx_arr + 6.0 * np.cos(y_idx_arr * 0.051)).astype(np.int32), 0, h - 1)

    for y in range(h):
        row_hole = hole_bool[y]
        if not row_hole.any():
            continue
        valid_xs = np.flatnonzero(~row_hole)
        if len(valid_xs) < 10:
            continue
        hole_xs = np.flatnonzero(row_hole)
        idx_r = np.searchsorted(valid_xs, hole_xs, side="left")
        idx_l = np.maximum(0, idx_r - 1)
        idx_r = np.minimum(len(valid_xs) - 1, idx_r)

        xl = valid_xs[idx_l]
        xr = valid_xs[idx_r]
        dl = np.where(hole_xs > xl, hole_xs - xl, 99999)
        dr = np.where(xr > hole_xs, xr - hole_xs, 99999)

        xl_safe = np.maximum(0, xl - safe_step)
        xr_safe = np.minimum(w - 1, xr + safe_step)
        span_l = np.maximum(6, np.minimum(band_limit, xl_safe + 1))
        span_r = np.maximum(6, np.minimum(band_limit, w - xr_safe))
        src_l = np.clip(xl_safe - _tri_fold(dl, span_l), 0, w - 1)
        src_r = np.clip(xr_safe + _tri_fold(dr, span_r), 0, w - 1)

        yl = int(y_jit_l_all[y])
        yr = int(y_jit_r_all[y])
        det_l = np.where((~hole_bool[yl, src_l])[:, None], detail[yl, src_l], detail[y, src_l])
        det_r = np.where((~hole_bool[yr, src_r])[:, None], detail[yr, src_r], detail[y, src_r])

        # Strong nearest-side dominance prevents blending opposite-side colors across the torso
        wl = 1.0 / np.maximum(1.0, dl.astype(np.float32) ** 2.4)
        wr = 1.0 / np.maximum(1.0, dr.astype(np.float32) ** 2.4)
        wl = np.where(dl < 90000, wl, 0.0)
        wr = np.where(dr < 90000, wr, 0.0)
        w_sum = np.maximum(1e-7, wl + wr)
        wl /= w_sum
        wr /= w_sum

        min_dist = np.minimum(dl, dr).astype(np.float32)
        atten = (amp_scale * np.clip(0.92 * np.exp(-min_dist / max(42.0, w * 0.13)) + 0.22, 0.22, 0.96))[:, None]
        blended_det = det_l * wl[:, None] + det_r * wr[:, None]
        cloned_detail[y, hole_xs] = np.clip(blended_det * atten, -68.0, 68.0)

    out = smooth_base.astype(np.float32) + cloned_detail
    return np.clip(out, 0, 255).astype(np.uint8), round(complexity, 3)


def synthesize_clean_background(rgb_arr: np.ndarray, union_alpha: np.ndarray) -> tuple[np.ndarray, float]:
    """Remove foreground subject(s) from L1 with tight boundary feather + texture continuation.
    Returns (clean_bg_rgb, bg_complexity_score in 0..1)."""
    h, w, _ = rgb_arr.shape
    # Tight dilation (4-6px) eliminates anti-aliased subject edge without creating an outward blurry halo!
    dilate_px = max(3, int(round(min(h, w) * 0.005)))
    raw_mask = ((union_alpha > 20).astype(np.uint8)) * 255
    mask_pil = Image.fromarray(raw_mask, mode="L").filter(ImageFilter.MaxFilter(size=(dilate_px * 2 + 1)))
    hole_u8 = np.array(mask_pil, dtype=np.uint8)
    hole_bool = hole_u8 > 32

    outer_ring_pil = mask_pil.filter(ImageFilter.MaxFilter(size=45))
    ring_mask = (np.array(outer_ring_pil, dtype=np.uint8) > 32) & (~hole_bool)

    pyramid_fill = _pyramid_harmonic_inpaint(rgb_arr, hole_bool)

    if HAS_CV2:
        scale = min(1.0, 720.0 / max(h, w))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        small_bgr = cv2.resize(rgb_arr[:, :, ::-1], (sw, sh), interpolation=cv2.INTER_AREA)
        small_m = (cv2.resize(hole_u8, (sw, sh), interpolation=cv2.INTER_NEAREST) > 32).astype(np.uint8) * 255
        telea_bgr = cv2.inpaint(small_bgr, small_m, inpaintRadius=max(5, int(14 * scale)), flags=cv2.INPAINT_TELEA)
        dist = cv2.distanceTransform(small_m, cv2.DIST_L2, 5)
        max_d = max(1.0, float(dist.max()))
        parallax_guard = max(16.0, sw * 0.085)
        deep_w = np.clip((dist - parallax_guard) / max(14.0, max_d * 0.38), 0.0, 1.0)[:, :, None]
        k_bokeh = max(15, int(round(min(sw, sh) * 0.10)) | 1)
        bokeh_bgr = cv2.GaussianBlur(telea_bgr, (k_bokeh, k_bokeh), 0)
        smooth_bgr = (telea_bgr.astype(np.float32) * (1.0 - deep_w * 0.80) + bokeh_bgr.astype(np.float32) * (deep_w * 0.80)).astype(np.uint8)
        telea_rgb = cv2.resize(smooth_bgr[:, :, ::-1], (w, h), interpolation=cv2.INTER_CUBIC)
        smooth_base = np.clip(telea_rgb.astype(np.float32) * 0.60 + pyramid_fill.astype(np.float32) * 0.40, 0, 255).astype(np.uint8)
    else:
        smooth_base = pyramid_fill

    textured, complexity = _inject_boundary_microtexture(rgb_arr, smooth_base, hole_bool, ring_mask)

    # Razor-tight 2.2px boundary blend so real exterior pixels stay 100% crisp right up to the cutout silhouette
    feather = np.array(mask_pil.filter(ImageFilter.GaussianBlur(radius=2.2)), dtype=np.float32)[:, :, None] / 255.0
    clean_bg = np.clip(textured.astype(np.float32) * feather + rgb_arr.astype(np.float32) * (1.0 - feather), 0, 255).astype(np.uint8)
    return clean_bg, complexity


def apply_external_background(rgb_arr: np.ndarray, union_alpha: np.ndarray, ext_bg_path: Path) -> np.ndarray:
    """Lock valid non-subject original background pixels and fill only the subject hole from Seedream image."""
    h, w, _ = rgb_arr.shape
    ext = load_exif_rgb(ext_bg_path).resize((w, h), Image.Resampling.LANCZOS)
    ext_arr = np.array(ext, dtype=np.uint8)
    dilate_px = max(9, int(round(min(h, w) * 0.018)))
    raw_mask = ((union_alpha > 18).astype(np.uint8)) * 255
    mask_pil = Image.fromarray(raw_mask, mode="L").filter(ImageFilter.MaxFilter(size=dilate_px | 1))
    feather = np.array(mask_pil.filter(ImageFilter.GaussianBlur(radius=max(4.0, dilate_px * 0.5))), dtype=np.float32)[:, :, None] / 255.0
    locked = np.clip(ext_arr.astype(np.float32) * feather + rgb_arr.astype(np.float32) * (1.0 - feather), 0, 255).astype(np.uint8)
    return locked


def defringe_foreground_rgba(rgb_arr: np.ndarray, alpha_arr: np.ndarray) -> np.ndarray:
    """Pull interior foreground RGB outward by 2px along semi-transparent edges to prevent bright background halos."""
    a_f = alpha_arr.astype(np.float32) / 255.0
    core_mask = (alpha_arr > 185).astype(np.float32)[:, :, None]
    premult = rgb_arr.astype(np.float32) * core_mask
    blur_p = np.stack(
        [np.array(Image.fromarray(np.clip(premult[:, :, c], 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.2)), dtype=np.float32) for c in range(3)],
        axis=2,
    )
    blur_w = np.array(
        Image.fromarray((core_mask[:, :, 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.2)),
        dtype=np.float32,
    )[:, :, None] / 255.0
    edge_rgb = np.where(blur_w > 1e-2, blur_p / np.maximum(blur_w, 1e-2), rgb_arr.astype(np.float32))
    # Only replace semi-transparent edge pixels (15 < alpha <= 185); core interior pixels stay 100% bit-exact!
    use_core = (alpha_arr > 185)[:, :, None]
    final_rgb = np.where(use_core, rgb_arr, np.clip(edge_rgb, 0, 255).astype(np.uint8))
    rgba = np.dstack([final_rgb, alpha_arr])
    # Zero out RGB where alpha == 0 for clean compression
    rgba[alpha_arr == 0] = 0
    return rgba


def frame_layers_to_target(
    bg_rgb: np.ndarray,
    fg_rgbas: list[np.ndarray],
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Frame background and foreground RGBA planes to target poster card dimensions without cutting the hero subject."""
    src_h, src_w, _ = bg_rgb.shape
    target_ratio = target_w / target_h
    src_ratio = src_w / src_h

    union_fg = np.zeros((src_h, src_w), dtype=np.uint8)
    for fg in fg_rgbas:
        union_fg = np.maximum(union_fg, fg[:, :, 3])
    ys, xs = np.where(union_fg > 28)
    if len(xs) > 0:
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        by0, by1 = int(ys.min()), int(ys.max()) + 1
    else:
        bx0, by0, bx1, by1 = 0, 0, src_w, src_h

    bw, bh = bx1 - bx0, by1 - by0
    bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)

    # Measure upper-core horizontal span (top 52% of foreground: head / product crown) so wide lower sleeves/elbows
    # can safely bleed off left/right edges instead of forcing artificial padded bars at the top!
    upper_cut_y = by0 + max(16, int(round(bh * 0.52)))
    u_ys, u_xs = np.where(union_fg[by0:upper_cut_y, :] > 28)
    if len(u_xs) > 0:
        core_x0, core_x1 = int(u_xs.min()), int(u_xs.max()) + 1
    else:
        core_x0, core_x1 = bx0, bx1
    core_w = core_x1 - core_x0
    core_cx = 0.5 * (core_x0 + core_x1)

    touches_bottom = (by1 >= src_h - max(6, int(src_h * 0.008)))

    pad_core_x = max(12, int(round(core_w * 0.06)))
    pad_margin_top = max(16, int(round(bh * 0.10)))
    pad_margin_bot = 0 if touches_bottom else max(10, int(round(bh * 0.04)))
    req_x0 = max(0, core_x0 - pad_core_x)
    req_x1 = min(src_w, core_x1 + pad_core_x)
    req_y0 = max(0, by0 - pad_margin_top)
    req_y1 = src_h if touches_bottom else min(src_h, by1 + pad_margin_bot)
    req_w = req_x1 - req_x0
    req_h = req_y1 - req_y0

    if abs(src_ratio - target_ratio) < 0.03:
        crop_w, crop_h = src_w, src_h
    elif src_ratio > target_ratio:
        # Source is wider than target card: prefer clean horizontal cover-crop keeping 100% real vertical pixels!
        crop_h = src_h
        crop_w = int(round(crop_h * target_ratio))
        if crop_w < req_w:
            crop_w = min(src_w, max(req_w, int(round(req_w * 1.02))))
            crop_h = int(round(crop_w / target_ratio))
    else:
        # Source is taller than target card
        crop_w = src_w
        crop_h = int(round(crop_w / target_ratio))
        if crop_h < req_h:
            crop_h = max(req_h, min(src_h, int(round(req_h * 1.02))))
            crop_w = int(round(crop_h * target_ratio))

    # Full-body excess-overhead trim: if subject head starts low (>25% down the image), zoom gently up to ~1.38x
    # so the subject commands the frame and their crown interlocks with the upper masthead headline in 3D!
    if by0 > src_h * 0.25 and crop_w <= src_w and crop_h <= src_h:
        target_headroom_ratio = 0.175
        zoom_h = int(round((req_y1 - by0) / (1.0 - target_headroom_ratio)))
        zoom_h = max(int(round(crop_h * 0.72)), min(crop_h, zoom_h))
        zoom_w = int(round(zoom_h * target_ratio))
        if zoom_w >= req_w:
            crop_h, crop_w = zoom_h, zoom_w

    # Center horizontally around upper-core & full-body blend so faces/crowns stay balanced
    ideal_cx = 0.65 * core_cx + 0.35 * bcx
    x0 = int(round(ideal_cx - crop_w * 0.5))
    min_headroom_px = int(round(crop_h * 0.14))

    if touches_bottom:
        # If tight headshot lacks 14% headroom above the head, expand crop_h slightly upward so back headline stays readable
        needed_h = (src_h - by0) + min_headroom_px
        if needed_h > crop_h:
            crop_h = needed_h
            crop_w = int(round(crop_h * target_ratio))
            x0 = int(round(ideal_cx - crop_w * 0.5))
        y0 = src_h - crop_h
    else:
        ideal_cy = bcy - 0.05 * crop_h
        y0 = int(round(ideal_cy - crop_h * 0.5))

    if crop_w <= src_w:
        x0 = max(0, min(src_w - crop_w, x0))
        if x0 > req_x0:
            x0 = req_x0
        if x0 + crop_w < req_x1:
            x0 = max(0, req_x1 - crop_w)

    if crop_h <= src_h and not touches_bottom:
        y0 = max(0, min(src_h - crop_h, y0))
        if y0 + crop_h < req_y1:
            y0 = min(src_h - crop_h, req_y1 - crop_h)
        if y0 > by0 - min_headroom_px:
            y0 = by0 - min_headroom_px

    x1 = x0 + crop_w
    y1 = y0 + crop_h
    needs_pad = (x0 < 0 or y0 < 0 or x1 > src_w or y1 > src_h)

    def extract_and_resize(arr: np.ndarray, is_rgba: bool) -> np.ndarray:
        if not needs_pad:
            sub = arr[y0:y1, x0:x1]
        else:
            ch = 4 if is_rgba else 3
            canvas = np.zeros((crop_h, crop_w, ch), dtype=np.uint8)
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(src_w, x1), min(src_h, y1)
            dx0, dy0 = sx0 - x0, sy0 - y0
            dx1, dy1 = dx0 + (sx1 - sx0), dy0 + (sy1 - sy0)
            canvas[dy0:dy1, dx0:dx1] = arr[sy0:sy1, sx0:sx1]
            if not is_rgba:
                # Edge-replicate + soft blur into padded ambient bands so background never has black bars
                hole = np.ones((crop_h, crop_w), dtype=bool)
                hole[dy0:dy1, dx0:dx1] = False
                canvas = _pyramid_harmonic_inpaint(canvas, hole)
            sub = canvas
        mode = "RGBA" if is_rgba else "RGB"
        pil_im = Image.fromarray(sub, mode=mode).resize((target_w, target_h), Image.Resampling.LANCZOS)
        return np.array(pil_im, dtype=np.uint8)

    out_bg = extract_and_resize(bg_rgb, is_rgba=False)
    out_fgs = [extract_and_resize(fg, is_rgba=True) for fg in fg_rgbas]

    # Compute normalized subject bbox in final poster card [0..1]
    u_final = np.zeros((target_h, target_w), dtype=np.uint8)
    for fg in out_fgs:
        u_final = np.maximum(u_final, fg[:, :, 3])
    fys, fxs = np.where(u_final > 28)
    if len(fxs) > 0:
        subj_box = [
            round(float(fxs.min()) / target_w, 4),
            round(float(fys.min()) / target_h, 4),
            round(float(fxs.max() + 1) / target_w, 4),
            round(float(fys.max() + 1) / target_h, 4),
        ]
    else:
        subj_box = [0.15, 0.2, 0.85, 0.9]

    meta = {
        "framing_mode": "adaptive-extended" if needs_pad else ("adaptive-crop" if (crop_w != src_w or crop_h != src_h) else "native"),
        "crop_window": [x0, y0, x1, y1],
        "subject_box_in_card": subj_box,
        "touches_bottom": bool(touches_bottom),
    }
    return out_bg, out_fgs, meta
