#!/usr/bin/env python3
"""Authentic freehand Christmas doodle & stroke-by-stroke handwriting animation engine (100% offline).

Built around genuine human finger/crayon sketch kinematics:
- Signature 'human_tree' (人形圣诞树): conical narrow-top to wide-bottom freehand fluffy crayon loops
  wrapping in 3D behind & in front of the subject, aligned to the actual head crown with a lopsided
  soft-glowing hand-painted yellow topper star, crooked 3-stroke cotton snowflakes, fuzzy crayon bauble dots,
  and shaky elastic-warped handwriting.
- Zero CAD symmetry, zero rigid geometric boxes, zero flat polygon fills.
- Pre-baked per-pixel drawing timestamp field T(x, y) propagated across all 2x brush fibres & glow so 60fps
  video reveals every doodle curve and handwritten character stroke-by-stroke with a glowing active nib!
"""
from __future__ import annotations

import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
FONTS_DIR = SCRIPT_DIR.parent / "assets" / "fonts"

HAND_FONTS = {
    "kid": "ComingSoon-Regular.ttf",
    "kid2": "AnnieUseYourTelescope-Regular.ttf",
    "school": "Schoolbell-Regular.ttf",
    "round": "Gaegu-Regular.ttf",
    "indie": "IndieFlower-Regular.ttf",
    "caps": "WaitingfortheSunrise.ttf",
    "script": "LaBelleAurore.ttf",
    "cn": "LongCang-Regular.ttf",
    "cn_round": "ZCOOLKuaiLe-Regular.ttf",
    "cn_fallback": "NotoSansSC-Bold.ttf",
}

WHITE = "#FFFFFF"
PASTEL_PINK = "#EE75A4"
PINE_GREEN = "#43BF53"
PINE_GREEN_2 = "#54CC65"
BERRY_RED = "#E84A54"
STAR_YELLOW = "#F6E264"
GLOW_YELLOW = "#FFF08E"
ICE_BLUE = "#66AAF0"

HUMAN_TREE_COLORS = ["#44C053", "#EC74A4", "#F3DF56", "#4AC459", "#5EA0EC", "#FFFFFF"]
RINGS_COLORS = [PASTEL_PINK, PINE_GREEN, PASTEL_PINK, STAR_YELLOW, ICE_BLUE, WHITE]
BAUBLE_COLORS = ["#E84852", "#F4DE52", "#EE72A2", "#5B9CE8"]

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
_CMAP_CACHE: dict[str, set[int]] = {}


def hex_to_rgb_u8(c: str | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(c, (tuple, list)):
        return (int(c[0]), int(c[1]), int(c[2]))
    s = str(c).strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def has_cjk(s: str) -> bool:
    return any("\u2e80" <= ch <= "\u9fff" or "\uf900" <= ch <= "\ufaff" or "\u3000" <= ch <= "\u303f" for ch in s)


def get_hand_font(key: str, px: float) -> ImageFont.FreeTypeFont:
    fname = HAND_FONTS.get(key, HAND_FONTS["kid"])
    fpath = str(FONTS_DIR / fname)
    sz = max(8, int(round(px)))
    ck = (fpath, sz)
    if ck not in _FONT_CACHE:
        _FONT_CACHE[ck] = ImageFont.truetype(fpath, sz)
    return _FONT_CACHE[ck]


def _char_supported_in_ttf(fpath: Path, ch: str) -> bool:
    if not ch or ch.isspace():
        return True
    key = str(fpath)
    if key not in _CMAP_CACHE:
        import check_font_glyphs as cfg_mod
        _CMAP_CACHE[key] = set(cfg_mod.supported_codepoints(fpath))
    return ord(ch) in _CMAP_CACHE[key]


def pick_char_font(ch: str, preferred_key: str, px: float) -> ImageFont.FreeTypeFont:
    if has_cjk(ch):
        cjk_key = preferred_key if preferred_key in ("cn", "cn_round") else "cn"
        p_main = FONTS_DIR / HAND_FONTS[cjk_key]
        if _char_supported_in_ttf(p_main, ch):
            return get_hand_font(cjk_key, px)
        return get_hand_font("cn_fallback", px)
    en_key = preferred_key if preferred_key not in ("cn", "cn_round") else "kid"
    p_en = FONTS_DIR / HAND_FONTS.get(en_key, HAND_FONTS["kid"])
    if _char_supported_in_ttf(p_en, ch):
        return get_hand_font(en_key, px)
    return get_hand_font("cn_fallback", px)


def verify_doodle_glyphs(strings: list[str]) -> list[str]:
    """Return any character across all strings not covered by bundled handwriting + CJK fallback fonts."""
    missing: list[str] = []
    p_fb = FONTS_DIR / HAND_FONTS["cn_fallback"]
    p_en = FONTS_DIR / HAND_FONTS["kid"]
    p_cn = FONTS_DIR / HAND_FONTS["cn"]
    for s in strings:
        for ch in str(s or ""):
            if ch in ("\n", "\r", "\t") or ch.isspace():
                continue
            if not (_char_supported_in_ttf(p_en, ch) or _char_supported_in_ttf(p_cn, ch) or _char_supported_in_ttf(p_fb, ch)):
                missing.append(ch)
    return list(dict.fromkeys(missing))


# ---------------------------------------------------------------------------
# Human Kinematics Spline & Authentic Fluffy / Crayon / Cotton / Chalk Brushes
# ---------------------------------------------------------------------------

def catmull_rom(pts: list[tuple[float, float]] | np.ndarray, n_per_seg: int = 16, closed: bool = False) -> np.ndarray:
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < 3:
        return P
    if closed:
        P = np.vstack([P[-1], P, P[0], P[1]])
    else:
        P = np.vstack([P[0], P, P[-1]])
    out = []
    t = np.linspace(0.0, 1.0, n_per_seg, endpoint=False)[:, None]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        seg = 0.5 * (
            2.0 * p1
            + (p2 - p0) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t * t)
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (t * t * t)
        )
        out.append(seg)
    out.append(P[-2][None])
    return np.vstack(out)


def resample_polyline(pts: np.ndarray, step_px: float = 1.4) -> np.ndarray:
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < 2:
        return P
    diffs = np.diff(P, axis=0)
    dists = np.sqrt((diffs * diffs).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(dists)])
    tot = float(cum[-1])
    if tot < 1e-4:
        return P[:1]
    n = max(2, int(math.ceil(tot / max(0.5, step_px))) + 1)
    s = np.linspace(0.0, tot, n)
    return np.stack([np.interp(s, cum, P[:, 0]), np.interp(s, cum, P[:, 1])], axis=1)


def _smooth_1d_noise(n: int, rng: np.random.Generator, corr: float) -> np.ndarray:
    corr = max(1.2, float(corr))
    k = int(corr * 3.0) + 1
    raw = rng.normal(0.0, 1.0, size=n + 2 * k)
    x = np.arange(-k, k + 1, dtype=np.float64)
    ker = np.exp(-0.5 * ((x / corr) ** 2))
    ker /= ker.sum()
    sm = np.convolve(raw, ker, mode="same")[k : k + n]
    return sm / (math.sqrt(float((ker * ker).sum())) + 1e-9)


def humanize_stroke(
    pts: list[tuple[float, float]] | np.ndarray,
    rng: np.random.Generator,
    wobble_px: float = 2.6,
    bow_px: float = 3.4,
    smooth_corners: bool = True,
) -> np.ndarray:
    """Apply wrist-pivot arc bow + low-frequency finger drift so no line ever looks mechanical."""
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < 2:
        return P
    if smooth_corners and len(P) >= 3:
        P = catmull_rom(P, n_per_seg=14, closed=False)
    P = resample_polyline(P, step_px=1.35)
    n = len(P)
    if n < 4:
        return P

    tan = np.gradient(P, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-tan[:, 1], tan[:, 0]], axis=1)

    u = np.linspace(0.0, 1.0, n)
    bow_sign = float(rng.choice([-1.0, 1.0]))
    s_harm = float(rng.uniform(-0.45, 0.45))
    bow_curve = bow_px * (bow_sign * np.sin(math.pi * u) + s_harm * np.sin(2.0 * math.pi * u))
    drift_lo = _smooth_1d_noise(n, rng, corr=max(14.0, n * 0.22)) * (wobble_px * 0.72)
    drift_md = _smooth_1d_noise(n, rng, corr=6.5) * (wobble_px * 0.34)
    disp = bow_curve + drift_lo + drift_md
    return P + nrm * disp[:, None]


def _grain(shape: tuple[int, int], rng: np.random.Generator, sigma: float = 0.8) -> np.ndarray:
    g = rng.random(shape, dtype=np.float32)
    g = cv2.GaussianBlur(g, (0, 0), sigma)
    g -= float(g.min())
    return g / (float(g.max()) + 1e-6)


def _fur2x(core: np.ndarray, length: float, rng: np.random.Generator, per: int = 3, val: tuple[float, float] = (0.42, 1.0), spread: float = 0.9) -> np.ndarray:
    """2x subpixel hairy brush fibres growing organically from stroke contours (signature fluffy/cotton look!)."""
    h, w = core.shape
    if h < 3 or w < 3:
        return np.zeros_like(core)
    big = cv2.resize(core, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
    binm = (big > 0.42).astype(np.uint8)
    out = np.zeros_like(binm)
    cnts, _ = cv2.findContours(binm, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    L2 = length * 2.0
    for c in cnts:
        pts = c[:, 0, :].astype(np.float32)
        n = len(pts)
        if n < 4:
            continue
        tan = np.roll(pts, -2, axis=0) - np.roll(pts, 2, axis=0)
        nang = np.arctan2(tan[:, 0], -tan[:, 1])
        m = len(pts)
        ang = nang[:, None] + rng.normal(0.0, spread, (m, per)) + np.where(rng.random((m, per)) < 0.5, 0.0, math.pi)
        L = L2 * (rng.uniform(0.24, 1.0, (m, per)) ** 0.88)
        v = (rng.uniform(val[0], val[1], (m, per)) * 255.0).astype(np.int32)
        ox = rng.uniform(-1.0, 1.0, (m, per))
        sx = pts[:, None, 0] + ox
        sy = pts[:, None, 1] + ox * 0.5
        ex = sx + np.cos(ang) * L
        ey = sy + np.sin(ang) * L
        for i in range(m):
            for k in range(per):
                cv2.line(out, (int(sx[i, k]), int(sy[i, k])), (int(ex[i, k]), int(ey[i, k])), int(v[i, k]), 1, cv2.LINE_AA)
    return cv2.resize(out.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_AREA) * 1.62


def stylize_brush(core: np.ndarray, brush: str, base_r: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray | None]:
    core = np.clip(core, 0.0, 1.0).astype(np.float32)
    t = max(1.6, base_r * 2.0)
    if brush == "fluffy":
        g = _grain(core.shape, rng, 0.65)
        body = core * (0.78 + 0.24 * g)
        fur = np.clip(_fur2x(core, max(2.2, t * 1.05), rng, per=3, spread=0.80), 0.0, 1.0)
        alpha = np.clip(np.maximum(body, fur * 0.86), 0.0, 1.0)
        gl = cv2.GaussianBlur(core, (0, 0), max(1.3, t * 1.35)) * 0.32
        return alpha, gl
    if brush == "cotton":
        g = _grain(core.shape, rng, 0.92)
        d = cv2.GaussianBlur(core, (0, 0), max(0.85, t * 0.48))
        a = np.clip((d * 1.68 - 0.30 + (g - 0.5) * 0.88) * 2.0, 0.0, 1.0)
        fur = np.clip(_fur2x(core, max(2.4, t * 1.18), rng, per=4, spread=1.10, val=(0.38, 0.94)), 0.0, 1.0)
        alpha = np.clip(np.maximum(a, fur * 0.80), 0.0, 1.0)
        gl = cv2.GaussianBlur(core, (0, 0), max(1.6, t * 2.0)) * 0.65
        return alpha, gl
    if brush == "crayon":
        g = _grain(core.shape, rng, 0.55)
        g2 = _grain(core.shape, rng, 1.45)
        soft = cv2.GaussianBlur(core, (0, 0), 0.58)
        rough = np.clip((soft - 0.43 + 0.42 * (g2 - 0.5)) * 2.55 + 0.5, 0.0, 1.0)
        holes = np.clip(0.32 + 1.52 * (g - 0.28), 0.28, 1.0)
        fur = np.clip(_fur2x(core, max(1.4, t * 0.62), rng, per=2, spread=1.0, val=(0.32, 0.80)), 0.0, 1.0)
        alpha = np.clip(np.maximum(rough * holes, fur * 0.70), 0.0, 1.0) * 0.97
        gl = cv2.GaussianBlur(core, (0, 0), max(1.0, t * 0.95)) * 0.18
        return alpha, gl
    if brush == "chalk":
        k = max(1, int(round(t * 0.32)))
        dil = cv2.dilate(core, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        dots = (rng.random(core.shape, dtype=np.float32) < 0.52).astype(np.float32)
        dots = cv2.GaussianBlur(dots, (0, 0), 0.62)
        alpha = np.clip(np.maximum(dil * (0.26 + 1.12 * dots), core * 0.60), 0.0, 1.0)
        gl = cv2.GaussianBlur(core, (0, 0), max(1.5, t * 1.55)) * 0.54
        return alpha, gl
    if brush == "marker":
        g = _grain(core.shape, rng, 0.8)
        alpha = np.clip(cv2.GaussianBlur(core, (0, 0), 0.55) * (0.90 + 0.12 * g), 0.0, 1.0)
        gl = cv2.GaussianBlur(core, (0, 0), max(1.3, t * 1.55)) * 0.46
        return alpha, gl
    if brush == "airbrush":
        b = (core > 0.42).astype(np.uint8)
        din = cv2.distanceTransform(b, cv2.DIST_L2, 3)
        dout = cv2.distanceTransform(1 - b, cv2.DIST_L2, 3)
        sd = din - dout
        r = max(2.5, float(din.max()))
        e = float(np.clip(max(t * 1.4, r * 0.36), 1.8, r * 0.58))
        g = _grain(core.shape, rng, 0.72)
        spray = (rng.random(core.shape, dtype=np.float32) < 0.52).astype(np.float32)
        a = np.clip(0.5 + (sd + (g - 0.5) * e * 1.45) / e, 0.0, 1.0)
        edge = (a > 0.02) & (a < 0.90)
        a = np.where(edge, a * (0.52 + 0.62 * spray), a)
        alpha = np.clip(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.55) * 0.94, 0.0, 1.0)
        gl = cv2.GaussianBlur(core, (0, 0), max(1.8, e * 0.85)) * 0.28
        return alpha, gl
    # "glow_star": soft dreamy painted star with luminous golden bloom (ref_8_starry / human_tree topper!)
    alpha = np.clip(cv2.GaussianBlur(core, (0, 0), max(1.4, t * 0.55)) * 0.92, 0.0, 1.0)
    gl = cv2.GaussianBlur(core, (0, 0), max(3.5, t * 2.5)) * 0.88
    return alpha, gl


def _propagate_timestamps(seed_time: np.ndarray, steps: int = 22) -> np.ndarray:
    t_map = seed_time.astype(np.float32).copy()
    if not (t_map > 0.0).any():
        return t_map
    k3 = np.ones((3, 3), dtype=np.uint8)
    for _ in range(steps):
        empty = t_map <= 0.0
        if not empty.any():
            break
        dil = cv2.dilate(t_map, k3)
        t_map = np.where(empty, dil, t_map)
    return t_map


# ---------------------------------------------------------------------------
# TimedDoodleCanvas
# ---------------------------------------------------------------------------

class TimedDoodleCanvas:
    def __init__(self, width: int, height: int, bg_ref_rgb: np.ndarray | None = None):
        self.W = int(width)
        self.H = int(height)
        self.rgba_f = np.zeros((self.H, self.W, 4), dtype=np.float32)
        self.time_map = np.zeros((self.H, self.W), dtype=np.float32)
        self.max_time = 0.0
        self.bg_ref = (bg_ref_rgb.astype(np.float32) / 255.0) if bg_ref_rgb is not None else None
        self._final_premult_u8: np.ndarray | None = None

    def _alpha_over_roi(
        self,
        bx0: int,
        by0: int,
        bx1: int,
        by1: int,
        a: np.ndarray,
        rgb_01: tuple[float, float, float],
        t_sub: np.ndarray,
    ) -> None:
        dst = self.rgba_f[by0:by1, bx0:bx1]
        a3 = a[:, :, None]
        src_pre = np.concatenate(
            [
                np.full_like(a3, rgb_01[0]) * a3,
                np.full_like(a3, rgb_01[1]) * a3,
                np.full_like(a3, rgb_01[2]) * a3,
                a3,
            ],
            axis=2,
        )
        dst[:] = src_pre + dst * (1.0 - a3)
        t_dst = self.time_map[by0:by1, bx0:bx1]
        paint_mask = (a > 0.03) & (t_sub > 0.0)
        # Earliest stroke arrival wins so crossing strokes NEVER un-draw an already painted center pixel!
        t_dst[paint_mask] = np.where(t_dst[paint_mask] <= 0.0, t_sub[paint_mask], np.minimum(t_dst[paint_mask], t_sub[paint_mask]))
        if paint_mask.any():
            self.max_time = max(self.max_time, float(t_sub[paint_mask].max()))

    def _composite_patch(
        self,
        x0: int,
        y0: int,
        alpha: np.ndarray,
        glow: np.ndarray | None,
        rgb_01: tuple[float, float, float],
        patch_time: np.ndarray,
        contrast_shadow: float = 0.36,
    ) -> None:
        ph, pw = alpha.shape
        ax0, ay0 = max(0, -x0), max(0, -y0)
        bx0, by0 = max(0, x0), max(0, y0)
        bx1, by1 = min(self.W, x0 + pw), min(self.H, y0 + ph)
        if bx1 <= bx0 or by1 <= by0:
            return

        a_sub = np.clip(alpha[ay0 : ay0 + (by1 - by0), ax0 : ax0 + (bx1 - bx0)], 0.0, 1.0)
        g_sub = np.clip(glow[ay0 : ay0 + (by1 - by0), ax0 : ax0 + (bx1 - bx0)], 0.0, 1.0) if glow is not None else None
        t_sub = patch_time[ay0 : ay0 + (by1 - by0), ax0 : ax0 + (bx1 - bx0)]

        # Soft subtle dark-slate airbrush cushion behind light/pastel crayon ink so handwriting pops over sunlit foliage!
        if contrast_shadow > 0.01 and (a_sub > 0.12).any():
            strength = contrast_shadow
            if self.bg_ref is not None:
                bg_roi = self.bg_ref[by0:by1, bx0:bx1]
                bg_lum = float((bg_roi[a_sub > 0.12] * np.array([0.299, 0.587, 0.114], dtype=np.float32)).sum(axis=1).mean())
                strength = contrast_shadow * float(np.clip((bg_lum - 0.22) / 0.45, 0.35, 1.15))
            sh_a = cv2.GaussianBlur(a_sub, (0, 0), 3.2) * strength
            self._alpha_over_roi(bx0, by0, bx1, by1, sh_a, (0.08, 0.11, 0.16), t_sub)

        if g_sub is not None:
            self._alpha_over_roi(bx0, by0, bx1, by1, g_sub * 0.78, rgb_01, t_sub)
        self._alpha_over_roi(bx0, by0, bx1, by1, a_sub, rgb_01, t_sub)

    def add_stroke_group(
        self,
        strokes: list[tuple[np.ndarray, float, float, float, bool]],
        color: str | tuple[int, int, int],
        brush: str,
        rng: np.random.Generator,
        opacity: float = 1.0,
        contrast_shadow: float = 0.0,
        filled_polys: list[tuple[np.ndarray, float, float]] | None = None,
    ) -> None:
        if not strokes and not filled_polys:
            return
        pts_list = [s[0] for s in strokes if len(s[0]) > 0]
        if filled_polys:
            pts_list.extend([fp[0] for fp in filled_polys if len(fp[0]) > 0])
        all_pts = np.vstack(pts_list)
        max_r = max([s[1] for s in strokes] + [6.0])
        pad = int(math.ceil(max_r * 6.5 + 26))
        x0 = max(-pad, int(math.floor(float(all_pts[:, 0].min()))) - pad)
        y0 = max(-pad, int(math.floor(float(all_pts[:, 1].min()))) - pad)
        x1 = min(self.W + pad, int(math.ceil(float(all_pts[:, 0].max()))) + pad)
        y1 = min(self.H + pad, int(math.ceil(float(all_pts[:, 1].max()))) + pad)
        if x1 <= x0 or y1 <= y0:
            return

        pw, ph = x1 - x0, y1 - y0
        ss = 2
        core_ss = np.zeros((ph * ss, pw * ss), dtype=np.uint8)
        seed_time = np.zeros((ph, pw), dtype=np.float32)

        if filled_polys:
            for poly_pts, t0_p, t1_p in filled_polys:
                q_ss = np.round((poly_pts - np.array([[x0, y0]])) * ss * 16.0).astype(np.int32)
                poly_mask_ss = np.zeros((ph * ss, pw * ss), dtype=np.uint8)
                cv2.fillPoly(poly_mask_ss, [q_ss], 255, cv2.LINE_AA, shift=4)
                core_ss = np.maximum(core_ss, poly_mask_ss)
                poly_1 = cv2.resize(poly_mask_ss, (pw, ph), interpolation=cv2.INTER_AREA) > 32
                ys_p, xs_p = np.where(poly_1)
                if len(xs_p) > 0:
                    cx_p, cy_p = float(xs_p.mean()), float(ys_p.mean())
                    rad_max = max(1.0, float(np.sqrt((xs_p - cx_p) ** 2 + (ys_p - cy_p) ** 2).max()))
                    rad_norm = np.sqrt((xs_p - cx_p) ** 2 + (ys_p - cy_p) ** 2) / rad_max
                    t_vals = np.maximum(0.02, t0_p + (t1_p - t0_p) * rad_norm)
                    seed_time[ys_p, xs_p] = np.where(seed_time[ys_p, xs_p] <= 0.0, t_vals, np.minimum(seed_time[ys_p, xs_p], t_vals))

        for pts, rad_px, t0, t1, taper in strokes:
            P = resample_polyline(pts, step_px=1.1)
            n = len(P)
            if n == 0:
                continue
            u = np.linspace(0.0, 1.0, n)
            p_wave = 1.0 + 0.20 * _smooth_1d_noise(n, rng, corr=max(8.0, n * 0.24))
            if taper and n >= 5:
                taper_in = np.clip(u / 0.14, 0.22, 1.0)
                taper_out = np.clip((1.0 - u) / 0.24, 0.12, 1.0)
                env = np.minimum(taper_in, taper_out)
            else:
                env = np.ones(n, dtype=np.float64)
            radii = np.clip(rad_px * p_wave * env, 0.55, rad_px * 1.48)
            times = np.maximum(0.02, t0 + (t1 - t0) * u)

            for i in range(n):
                cx_ss = int(round((P[i, 0] - x0) * ss * 16.0))
                cy_ss = int(round((P[i, 1] - y0) * ss * 16.0))
                r_ss = max(6, int(round(radii[i] * ss * 16.0)))
                cv2.circle(core_ss, (cx_ss, cy_ss), r_ss, 255, -1, cv2.LINE_AA, shift=4)

                cx_1 = int(round(P[i, 0] - x0))
                cy_1 = int(round(P[i, 1] - y0))
                r_1 = max(1, int(round(radii[i] + 1.0)))
                if 0 <= cx_1 < pw and 0 <= cy_1 < ph:
                    tmp = np.zeros((ph, pw), dtype=np.uint8)
                    cv2.circle(tmp, (cx_1, cy_1), r_1, 1, -1)
                    m_c = tmp > 0
                    seed_time[m_c] = np.where(seed_time[m_c] <= 0.0, float(times[i]), np.minimum(seed_time[m_c], float(times[i])))

        core = cv2.resize(core_ss, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if float(core.max()) <= 0.01:
            return
        alpha, glow = stylize_brush(core, brush, max_r, rng)
        t_prop = _propagate_timestamps(seed_time, steps=int(math.ceil(max_r * 3.8 + 16)))
        rgb_u8 = hex_to_rgb_u8(color)
        rgb_01 = (rgb_u8[0] / 255.0, rgb_u8[1] / 255.0, rgb_u8[2] / 255.0)
        self._composite_patch(x0, y0, alpha * opacity, (glow * opacity if glow is not None else None), rgb_01, t_prop, contrast_shadow=contrast_shadow)

    def add_handwritten_phrase(
        self,
        text: str,
        center_xy: tuple[float, float],
        px_size: float,
        font_key: str,
        brush: str,
        color: str | list[str],
        t_start: float,
        t_end: float,
        rng: np.random.Generator,
        rot_deg: float = -3.0,
        align: str = "center",
        kid_mixed_case: bool = False,
        jitter: float = 1.12,
        max_width_px: float | None = None,
    ) -> tuple[int, int, int, int]:
        """Render genuinely wobbly, curved-baseline handwriting that writes itself out letter-by-letter & stroke-by-stroke!"""
        raw_lines = [ln for ln in str(text).split("\n") if ln.strip()]
        if not raw_lines:
            return (0, 0, 0, 0)

        lines: list[str] = []
        for ln in raw_lines:
            if kid_mixed_case and not has_cjk(ln):
                chars = []
                for idx, ch in enumerate(ln):
                    if ch in "tnervsolwk" and idx > 0 and rng.random() < 0.36:
                        chars.append(ch.upper())
                    else:
                        chars.append(ch)
                lines.append("".join(chars))
            else:
                lines.append(ln)

        # Auto-fit px_size if wider than max_width_px
        def _measure_lines(sz_try: float) -> list[float]:
            ws = []
            for ln in lines:
                w_acc = 0.0
                for ch in ln:
                    fnt = pick_char_font(ch, font_key, sz_try)
                    w_acc += fnt.getlength(ch) * (1.16 if not has_cjk(ch) else 1.04)
                ws.append(w_acc)
            return ws

        line_widths = _measure_lines(px_size)
        if max_width_px is not None and max(line_widths) > max_width_px:
            px_size = max(24.0, px_size * (max_width_px / max(1.0, max(line_widths))) * 0.96)
            line_widths = _measure_lines(px_size)

        line_colors = color if isinstance(color, list) else [color] * len(lines)
        total_chars = max(1, sum(len(ln.replace(" ", "")) for ln in lines))
        dt_char = (t_end - t_start) / float(total_chars)

        line_gap = 1.24
        pad = int(round(px_size * 1.2)) + 26
        W_box = int(math.ceil(max(line_widths + [px_size]) + pad * 2))
        H_box = int(math.ceil(len(lines) * px_size * line_gap + pad * 2))

        char_cursor = 0
        overall_bbox = [self.W, self.H, 0, 0]

        for li, ln in enumerate(lines):
            mask_l = np.zeros((H_box, W_box), dtype=np.float32)
            time_l = np.zeros((H_box, W_box), dtype=np.float32)
            lw = line_widths[li]
            if align == "left":
                x_cur = float(pad)
            elif align == "right":
                x_cur = float(W_box - pad - lw)
            else:
                x_cur = float((W_box - lw) * 0.5)
            y_base = pad + li * px_size * line_gap
            arch_amp = float(rng.uniform(-0.11, 0.13)) * px_size * jitter
            slope_drift = float(rng.normal(0.0, 0.035)) * jitter

            n_ln = max(1, len(ln))
            for ci, ch in enumerate(ln):
                u_line = ci / max(1.0, float(n_ln - 1))
                ch_scale = 1.0 + float(rng.normal(0.0, 0.088 * jitter))
                s_px = px_size * ch_scale
                fnt = pick_char_font(ch, font_key, s_px)
                adv = fnt.getlength(ch) * (1.16 if not has_cjk(ch) else 1.04) * (1.0 + float(rng.normal(0.0, 0.045 * jitter)))

                if ch.strip():
                    t_c0 = max(0.03, t_start + char_cursor * dt_char)
                    t_c1 = max(t_c0 + 0.02, t_start + (char_cursor + 1) * dt_char)
                    char_cursor += 1

                    bb = fnt.getbbox(ch)
                    gw = max(8, (bb[2] if bb else int(s_px)) + int(s_px * 0.6))
                    gh = max(8, int(s_px * 1.78))
                    im = Image.new("L", (gw, gh), 0)
                    ImageDraw.Draw(im).text((int(s_px * 0.26), int(s_px * 0.14)), ch, font=fnt, fill=255)
                    ang = float(rng.normal(0.0, 6.8 * jitter))
                    im = im.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True)
                    g = np.asarray(im, dtype=np.float32) / 255.0

                    ys_nz, xs_nz = np.where(g > 0.08)
                    t_glyph = np.zeros_like(g)
                    if len(xs_nz) > 0:
                        ux = (xs_nz - xs_nz.min()) / max(1.0, float(xs_nz.max() - xs_nz.min()))
                        uy = (ys_nz - ys_nz.min()) / max(1.0, float(ys_nz.max() - ys_nz.min()))
                        prog = np.clip(0.55 * ux + 0.45 * uy, 0.0, 1.0)
                        t_glyph[ys_nz, xs_nz] = t_c0 + (t_c1 - t_c0) * prog

                    arch_y = -arch_amp * math.sin(math.pi * u_line)
                    bounce_y = float(rng.normal(0.0, 0.075 * s_px * jitter))
                    gx = int(round(x_cur - s_px * 0.24 - (im.width - gw) * 0.5))
                    gy = int(round(y_base + (px_size - s_px) * 0.65 + arch_y + bounce_y + slope_drift * ci * s_px * 0.20 - (im.height - gh) * 0.5))

                    x0_p, y0_p = max(0, gx), max(0, gy)
                    x1_p, y1_p = min(W_box, gx + g.shape[1]), min(H_box, gy + g.shape[0])
                    if x1_p > x0_p and y1_p > y0_p:
                        sub_g = g[y0_p - gy : y1_p - gy, x0_p - gx : x1_p - gx]
                        sub_t = t_glyph[y0_p - gy : y1_p - gy, x0_p - gx : x1_p - gx]
                        upd = sub_g > mask_l[y0_p:y1_p, x0_p:x1_p]
                        mask_l[y0_p:y1_p, x0_p:x1_p] = np.where(upd, sub_g, mask_l[y0_p:y1_p, x0_p:x1_p])
                        time_l[y0_p:y1_p, x0_p:x1_p] = np.where(upd & (sub_t > 0), sub_t, time_l[y0_p:y1_p, x0_p:x1_p])

                x_cur += adv

            if float(mask_l.max()) <= 0.02:
                continue

            def _tremor_field(sig: float) -> np.ndarray:
                n_arr = rng.normal(0.0, 1.0, (H_box, W_box)).astype(np.float32)
                sm = cv2.GaussianBlur(n_arr, (0, 0), max(1.6, sig))
                return sm / (float(sm.std()) + 1e-6)

            s1, s2 = max(2.2, px_size * 0.14), max(4.5, px_size * 0.42)
            a1, a2 = jitter * px_size * 0.038, jitter * px_size * 0.028
            dx = _tremor_field(s1) * a1 + _tremor_field(s2) * a2
            dy = _tremor_field(s1) * a1 + _tremor_field(s2) * a2
            gy_grid, gx_grid = np.indices((H_box, W_box), dtype=np.float32)
            mask_l = cv2.remap(mask_l, gx_grid + dx, gy_grid + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            time_l = cv2.remap(time_l, gx_grid + dx, gy_grid + dy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            if abs(rot_deg) > 0.25:
                M = cv2.getRotationMatrix2D((W_box * 0.5, H_box * 0.5), -rot_deg, 1.0)
                mask_l = cv2.warpAffine(mask_l, M, (W_box, H_box), flags=cv2.INTER_LINEAR, borderValue=0)
                time_l = cv2.warpAffine(time_l, M, (W_box, H_box), flags=cv2.INTER_NEAREST, borderValue=0)

            # Thin glyph stems via medial distance-ridge extraction so letters look written with a fine crayon/pen nib!
            bin_2x = (cv2.resize(mask_l, (W_box * 2, H_box * 2), interpolation=cv2.INTER_LINEAR) > 0.36).astype(np.uint8)
            dist_2x = cv2.distanceTransform(bin_2x, cv2.DIST_L2, 3)
            loc_max = cv2.dilate(dist_2x, np.ones((3, 3), dtype=np.uint8))
            ridge_2x = ((dist_2x > 0.45) & (dist_2x >= loc_max - 0.38)).astype(np.uint8) * 255
            nib_r = max(1, int(round(max(1.5, px_size * 0.026))))
            thin_2x = cv2.dilate(ridge_2x, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * nib_r + 1, 2 * nib_r + 1)))
            mask_l = cv2.resize(thin_2x.astype(np.float32) / 255.0, (W_box, H_box), interpolation=cv2.INTER_AREA)

            alpha, glow = stylize_brush(mask_l, brush, max(1.4, px_size * 0.028), rng)
            t_prop = _propagate_timestamps(time_l, steps=18)

            col_str = line_colors[min(li, len(line_colors) - 1)]
            rgb_u8 = hex_to_rgb_u8(col_str)
            rgb_01 = (rgb_u8[0] / 255.0, rgb_u8[1] / 255.0, rgb_u8[2] / 255.0)
            px0 = int(round(center_xy[0] - W_box * 0.5))
            py0 = int(round(center_xy[1] - H_box * 0.5))

            nz_y, nz_x = np.where(alpha > 0.05)
            if len(nz_x) > 0:
                safe_mx = int(round(self.W * 0.095))
                safe_my = int(round(self.H * 0.088))
                ink_x0 = px0 + int(nz_x.min())
                ink_x1 = px0 + int(nz_x.max())
                ink_y0 = py0 + int(nz_y.min())
                ink_y1 = py0 + int(nz_y.max())
                if ink_x0 < safe_mx:
                    px0 += (safe_mx - ink_x0)
                elif ink_x1 > self.W - safe_mx:
                    px0 -= (ink_x1 - (self.W - safe_mx))
                if ink_y0 < safe_my:
                    py0 += (safe_my - ink_y0)
                elif ink_y1 > self.H - safe_my:
                    py0 -= (ink_y1 - (self.H - safe_my))

            self._composite_patch(px0, py0, alpha, glow, rgb_01, t_prop, contrast_shadow=0.22)

            if len(nz_x) > 0:
                overall_bbox[0] = min(overall_bbox[0], px0 + int(nz_x.min()))
                overall_bbox[1] = min(overall_bbox[1], py0 + int(nz_y.min()))
                overall_bbox[2] = max(overall_bbox[2], px0 + int(nz_x.max()))
                overall_bbox[3] = max(overall_bbox[3], py0 + int(nz_y.max()))

        return (overall_bbox[0], overall_bbox[1], overall_bbox[2], overall_bbox[3])

    def finalize_premult(self) -> np.ndarray:
        if self._final_premult_u8 is None:
            self._final_premult_u8 = np.clip(np.round(self.rgba_f * 255.0), 0, 255).astype(np.uint8)
        return self._final_premult_u8

    def evaluate_at(self, t_sec: float, feather_sec: float = 0.055) -> np.ndarray:
        full = self.finalize_premult()
        if t_sec >= self.max_time + feather_sec + 0.05 or self.max_time <= 0.0:
            return full
        if t_sec <= 0.01:
            return np.zeros_like(full)

        dt = t_sec - self.time_map
        active = self.time_map > 0.0
        rev = np.where(active, np.clip(dt / max(0.015, feather_sec), 0.0, 1.0), 0.0)
        tip_boost = np.where(active & (dt > 0.0) & (dt < 0.075), 1.0 + 0.22 * np.exp(-(((dt - 0.025) / 0.025) ** 2)), 1.0)
        mult = (rev * tip_boost)[:, :, None]
        out = np.clip(full.astype(np.float32) * mult, 0.0, 255.0).astype(np.uint8)
        out[:, :, :3] = np.minimum(out[:, :, :3], out[:, :, 3:4])
        return out


# ---------------------------------------------------------------------------
# Subject Anatomy Analyzer (Finds exact Head Crown vs Torso/Legs Spine!)
# ---------------------------------------------------------------------------

def analyze_subject_spine(fg_alpha: np.ndarray) -> dict:
    """Measure exact head crown center, neck/shoulder start, and per-height horizontal body span
    so 'human_tree' topper star & conical spiral rings wrap the REAL body naturally!"""
    H, W = fg_alpha.shape
    ys, xs = np.where(fg_alpha > 32)
    if len(xs) == 0:
        return {
            "box_px": [int(W * 0.25), int(H * 0.2), int(W * 0.75), int(H * 0.95)],
            "head_cx": W * 0.5,
            "head_top_y": H * 0.2,
            "chin_y": H * 0.34,
            "feet_y": H * 0.95,
            "alpha": fg_alpha,
        }
    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    bh = max(20, by1 - by0)

    # Top 13% of foreground mask = head / cap crown!
    crown_y1 = min(H, by0 + max(14, int(round(bh * 0.13))))
    c_ys, c_xs = np.where(fg_alpha[by0:crown_y1, :] > 32)
    head_cx = float(np.median(c_xs)) if len(c_xs) > 0 else 0.5 * (bx0 + bx1)
    chin_y = by0 + bh * 0.22

    return {
        "box_px": [bx0, by0, bx1, by1],
        "head_cx": head_cx,
        "head_top_y": float(by0),
        "chin_y": float(chin_y),
        "feet_y": float(by1),
        "alpha": fg_alpha,
    }


def _body_span_at_y(fg_alpha: np.ndarray, y_center: float, band_half: int = 18) -> tuple[float, float]:
    H, W = fg_alpha.shape
    y0 = max(0, int(round(y_center)) - band_half)
    y1 = min(H, int(round(y_center)) + band_half)
    _, xs = np.where(fg_alpha[y0:y1, :] > 32)
    if len(xs) < 6:
        return (W * 0.35, W * 0.65)
    return (float(np.percentile(xs, 3)), float(np.percentile(xs, 97)))


# ---------------------------------------------------------------------------
# Signature Freehand Motifs: Human Christmas Tree, Wrapped Rings, Stars, Snowflakes, Notes
# ---------------------------------------------------------------------------

def draw_freehand_glowing_star(
    canvas: TimedDoodleCanvas,
    cx: float,
    cy: float,
    radius: float,
    color: str,
    t0: float,
    t1: float,
    rng: np.random.Generator,
    sketch_outline: bool = False,
) -> None:
    """Solid filled, soft fuzzy-edged lopsided pale-yellow 5-point star (exact match to human_tree reference!)."""
    tilt = math.radians(float(rng.uniform(-12.0, -4.0)))
    base_degs = [-90.0, -18.0, 54.0, 126.0, -162.0]
    outer_pts: list[tuple[float, float]] = []
    for idx_a, d_ang in enumerate(base_degs):
        a = math.radians(d_ang + float(rng.uniform(-6.5, 6.5))) + tilt
        # Slight natural hand asymmetry (top/side arm slightly longer)
        r = radius * (float(rng.uniform(0.94, 1.14)) if idx_a in (0, 4) else float(rng.uniform(0.86, 1.06)))
        outer_pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))

    star_ring: list[tuple[float, float]] = []
    for k in range(5):
        p_out = outer_pts[k]
        p_next = outer_pts[(k + 1) % 5]
        ang_mid = math.atan2(0.5 * (p_out[1] + p_next[1]) - cy, 0.5 * (p_out[0] + p_next[0]) - cx)
        r_in = radius * float(rng.uniform(0.42, 0.50))
        star_ring.append(p_out)
        star_ring.append((cx + math.cos(ang_mid) * r_in, cy + math.sin(ang_mid) * r_in))

    # Smooth slightly rounded hand-drawn tips via Catmull-Rom closed spline with creamy pastel glow_star edge!
    soft_poly = catmull_rom(star_ring, n_per_seg=8, closed=True)
    canvas.add_stroke_group(
        strokes=[],
        color=color,
        brush="glow_star",
        rng=rng,
        opacity=0.98,
        contrast_shadow=0.0,
        filled_polys=[(soft_poly, t0, t1)],
    )


def draw_freehand_crooked_snowflake(
    canvas: TimedDoodleCanvas,
    cx: float,
    cy: float,
    radius: float,
    color: str,
    brush: str,
    t0: float,
    t1: float,
    rng: np.random.Generator,
    with_ticks: bool = True,
) -> None:
    """Delicate fluffy cotton / crayon dendritic snowflake with natural hand asymmetry (zero dark center!)."""
    base_rot = float(rng.uniform(-0.32, 0.32))
    arm_angles = [
        -math.pi * 0.5 + base_rot + float(rng.normal(0.0, 0.06)),
        -math.pi * 0.5 + base_rot + math.pi * float(rng.uniform(0.31, 0.36)),
        -math.pi * 0.5 + base_rot + math.pi * float(rng.uniform(0.65, 0.71)),
    ]
    strokes: list[tuple[np.ndarray, float, float, float, bool]] = []
    rad_w = max(0.95, radius * 0.025)
    main_dur = (t1 - t0) * (0.55 if with_ticks else 1.0)

    tips: list[tuple[float, float, float, float]] = []
    for k, ang in enumerate(arm_angles):
        L1 = radius * float(rng.uniform(0.88, 1.06))
        L2 = radius * float(rng.uniform(0.88, 1.06))
        pa = (cx - math.cos(ang) * L1, cy - math.sin(ang) * L1)
        pb = (cx + math.cos(ang) * L2, cy + math.sin(ang) * L2)
        pts = humanize_stroke([pa, pb], rng, wobble_px=max(0.7, radius * 0.024), bow_px=radius * 0.025, smooth_corners=False)
        st0 = t0 + main_dur * (k / 3.0)
        st1 = t0 + main_dur * ((k + 1) / 3.0)
        strokes.append((pts, rad_w, st0, st1, True))
        tips.append((cx, cy, ang + math.pi, L1))
        tips.append((cx, cy, ang, L2))

    if with_ticks:
        tick_start = t0 + main_dur
        dt_t = (t1 - tick_start) / max(1, len(tips))
        for idx_c, (ox, oy, ang, L) in enumerate(tips):
            for frac, t_scale in ((0.52, 0.28), (0.78, 0.18)):
                bx = ox + math.cos(ang) * (L * frac)
                by = oy + math.sin(ang) * (L * frac)
                tl1 = L * t_scale * float(rng.uniform(0.88, 1.12))
                tl2 = L * t_scale * float(rng.uniform(0.88, 1.12))
                al = ang - float(rng.uniform(0.74, 0.92))
                ar = ang + float(rng.uniform(0.74, 0.92))
                v_pts = [
                    (bx + math.cos(al) * tl1, by + math.sin(al) * tl1),
                    (bx, by),
                    (bx + math.cos(ar) * tl2, by + math.sin(ar) * tl2),
                ]
                pts_v = humanize_stroke(v_pts, rng, wobble_px=0.5, bow_px=0.45, smooth_corners=True)
                ts0 = tick_start + idx_c * dt_t
                strokes.append((pts_v, rad_w * 0.76, ts0, ts0 + dt_t, True))

    eff_brush = "fluffy" if brush == "cotton" else brush
    canvas.add_stroke_group(strokes, color, eff_brush, rng, contrast_shadow=0.0)


def draw_human_christmas_tree_or_rings(
    back_canvas: TimedDoodleCanvas,
    front_canvas: TimedDoodleCanvas,
    spine: dict,
    conical_tree: bool,
    t_start: float,
    t_end: float,
    rng: np.random.Generator,
) -> list[tuple[int, int, int, int]]:
    """Exact signature 'Human Christmas Tree' (uploaded reference!):
    - Solid soft-edged pale-yellow 5-point topper star floating cleanly above the head
    - 6 conical fluffy crayon loops [Green, Pink, Yellow, Green, Blue, White] flaring from shoulders to feet
      (back half behind subject on back_canvas, front half in front on front_canvas)
    - 3 fluffy white cotton dendritic snowflakes + 4 fuzzy airbrush bauble dots [Red, Yellow, Pink, Blue] on the loops!"""
    W, H = front_canvas.W, front_canvas.H
    bx0, by0, bx1, by1 = spine["box_px"]
    bh = by1 - by0
    fg_alpha = spine["alpha"]
    head_cx = spine["head_cx"]
    head_top_y = spine["head_top_y"]
    reserved_boxes: list[tuple[int, int, int, int]] = []

    cur_t = t_start
    if conical_tree:
        star_r = max(34.0, min(W, H) * 0.048)
        min_star_y = H * 0.092 + star_r
        star_cy = max(min_star_y, head_top_y - star_r * 1.32)
        star_cx = float(np.clip(head_cx + rng.normal(0.0, 4.0), W * 0.12 + star_r, W * 0.88 - star_r))
        t_star_end = cur_t + 0.36
        draw_freehand_glowing_star(front_canvas, star_cx, star_cy, star_r, "#FFF07C", cur_t, t_star_end, rng)
        reserved_boxes.append((int(star_cx - star_r * 1.95), int(star_cy - star_r * 1.65), int(star_cx + star_r * 1.95), int(star_cy + star_r * 1.65)))
        # Also reserve head/cap crown buffer so handwritten text keeps >= 24px breathing room from cap & face
        reserved_boxes.append((int(head_cx - max(96.0, (bx1 - bx0) * 0.26)), int(head_top_y - 26), int(head_cx + max(96.0, (bx1 - bx0) * 0.26)), int(spine["chin_y"] + 16)))
        cur_t = t_star_end - 0.04

    ya = max(spine["chin_y"] + bh * 0.025, by0 + bh * 0.225)
    # Keep white base ring & bottom snowflake safely inside the 1.10x-1.13x zoom card viewport!
    yb = min(H * 0.858, by1 - bh * 0.055)
    n_rings = 6

    raw_u = np.sort(np.linspace(0.0, 1.0, n_rings) + rng.normal(0.0, 0.024, size=n_rings))
    raw_u[0], raw_u[-1] = 0.0, 1.0
    ys = ya + (yb - ya) * raw_u

    t_loops_end = cur_t + (t_end - cur_t) * 0.74
    dt_ring = (t_loops_end - cur_t) / float(n_rings)
    # Airy, delicate fluffy crayon stroke width matching reference!
    rad_stroke = max(2.1, min(W, H) * 0.0029)
    palette = HUMAN_TREE_COLORS if conical_tree else RINGS_COLORS

    bot_l, bot_r = _body_span_at_y(fg_alpha, ys[-2], band_half=28)
    bot_body_cx = 0.5 * (bot_l + bot_r)
    sh_l, sh_r = _body_span_at_y(fg_alpha, ys[0], band_half=24)
    top_hw = max(72.0, 0.5 * (sh_r - sh_l) * 1.16)
    bot_hw = min(W * 0.45, max(top_hw * 1.88, 0.5 * (bx1 - bx0) * 1.52))

    ring_geoms: list[dict] = []

    for i in range(n_rings):
        u_cone = i / float(n_rings - 1)
        ry_center = float(ys[i])
        loc_l, loc_r = _body_span_at_y(fg_alpha, ry_center, band_half=22)
        loc_cx = 0.5 * (loc_l + loc_r)
        loc_hw = max(44.0, 0.5 * (loc_r - loc_l))

        if conical_tree:
            spine_cx = head_cx * (1.0 - 0.78 * u_cone) + bot_body_cx * (0.78 * u_cone) + float(rng.normal(0.0, 6.0))
            cone_hw = top_hw + (bot_hw - top_hw) * (u_cone ** 1.04)
            target_hw = max(loc_hw * 1.08 + 14.0, cone_hw)
        else:
            spine_cx = loc_cx + float(rng.normal(0.0, 10.0))
            target_hw = loc_hw * float(rng.uniform(1.16, 1.46))

        safe_side_x = W * 0.095
        rx_l = max(48.0, min(spine_cx - safe_side_x, target_hw * float(rng.uniform(0.94, 1.06))))
        rx_r = max(48.0, min(W - safe_side_x - spine_cx, target_hw * float(rng.uniform(0.94, 1.06))))
        ry_h = max(18.0, (rx_l + rx_r) * float(rng.uniform(0.082, 0.118)))

        tilt_deg = float(rng.uniform(-4.2, 4.2)) * (1.0 - 0.5 * (i == n_rings - 1))
        tilt_rad = math.radians(tilt_deg)
        ct, st_ang = math.cos(tilt_rad), math.sin(tilt_rad)

        dir_sign = 1.0 if (i % 2 == 0) else -1.0
        a_start = float(rng.uniform(-0.88, -0.56)) * math.pi
        a_sweep = float(rng.uniform(1.92, 2.18)) * math.pi
        n_pts = 160
        angs = a_start + dir_sign * np.linspace(0.0, a_sweep, n_pts)
        u_loop = np.linspace(0.0, 1.0, n_pts)

        egg_wob = 1.0 + 0.055 * np.sin(angs * 2.0 + float(rng.uniform(0.0, 6.2)))
        rx_arr = np.where(np.cos(angs) < 0, rx_l, rx_r) * egg_wob
        lx = rx_arr * np.cos(angs)
        ly = ry_h * np.sin(angs) + u_loop * float(rng.uniform(6.0, 16.0))
        px = spine_cx + lx * ct - ly * st_ang
        py = ry_center + lx * st_ang + ly * ct

        curve = humanize_stroke(np.stack([px, py], axis=1), rng, wobble_px=2.2, bow_px=1.8, smooth_corners=False)
        m_pts = len(curve)
        angs_res = np.interp(np.linspace(0.0, 1.0, m_pts), u_loop, angs)
        is_front = np.sin(angs_res) >= -0.04

        tr0 = cur_t + i * dt_ring
        tr1 = tr0 + dt_ring * 1.06
        col = palette[i % len(palette)]

        reserved_boxes.append((int(spine_cx - rx_l - 14), int(ry_center - ry_h - 16), int(spine_cx + rx_r + 14), int(ry_center + ry_h + 22)))
        ring_geoms.append({"cx": spine_cx, "cy": ry_center, "rx_l": rx_l, "rx_r": rx_r, "ry": ry_h, "t_done": tr1})

        back_runs: list[tuple[np.ndarray, float, float, float, bool]] = []
        front_runs: list[tuple[np.ndarray, float, float, float, bool]] = []
        run_start = 0
        for k in range(1, m_pts + 1):
            if k == m_pts or (is_front[k] != is_front[run_start]):
                i0 = max(0, run_start - 1)
                i1 = min(m_pts, k + 1)
                seg_pts = curve[i0:i1]
                ts0 = tr0 + (tr1 - tr0) * (i0 / max(1, m_pts - 1))
                ts1 = tr0 + (tr1 - tr0) * ((i1 - 1) / max(1, m_pts - 1))
                taper_flag = (run_start == 0) or (k == m_pts)
                if is_front[run_start]:
                    front_runs.append((seg_pts, rad_stroke, ts0, ts1, taper_flag))
                else:
                    back_runs.append((seg_pts, rad_stroke * 0.90, ts0, ts1, taper_flag))
                run_start = k

        back_canvas.add_stroke_group(back_runs, col, "fluffy", rng, opacity=0.76, contrast_shadow=0.0)
        front_canvas.add_stroke_group(front_runs, col, "fluffy", rng, opacity=0.98, contrast_shadow=0.0)

    # 3) Exact reference placements: 3 lacy fluffy white snowflakes (top-left ring 1, lower-right ring 4, bottom-left ring 5)
    sf_specs = [
        (1, -0.56, 0.056),  # Upper-left on pink/green zone
        (4, +0.62, 0.054),  # Lower-right on blue/green zone
        (5, -0.64, 0.058),  # Bottom-left on white base ring
    ]
    for idx_s, (ri, x_frac, sz_frac) in enumerate(sf_specs):
        rg = ring_geoms[min(ri, len(ring_geoms) - 1)]
        sf_r = max(32.0, min(W, H) * sz_frac)
        sx = float(np.clip(rg["cx"] + (rg["rx_r"] * x_frac if x_frac > 0 else rg["rx_l"] * x_frac), W * 0.095 + sf_r, W * 0.905 - sf_r))
        sy = float(np.clip(rg["cy"] + rg["ry"] * 0.32, H * 0.09 + sf_r, H * 0.895 - sf_r))
        t_sf0 = max(rg["t_done"] - 0.05, t_loops_end - 0.35 + idx_s * 0.18)
        draw_freehand_crooked_snowflake(front_canvas, sx, sy, sf_r, WHITE, "fluffy", t_sf0, t_sf0 + 0.28, rng, with_ticks=True)

    # 4) Exact reference placements: 4 cute plump fuzzy airbrushed bauble dots [Red, Yellow, Pink, Blue] nestled on the rings!
    bauble_specs = [
        (1, +0.58, BAUBLE_COLORS[0]),  # Red dot on right of pink ring
        (2, -0.34, BAUBLE_COLORS[1]),  # Yellow dot on left-front of yellow ring
        (3, +0.55, BAUBLE_COLORS[2]),  # Pink dot on right of lower green ring
        (4, -0.46, BAUBLE_COLORS[3]),  # Blue dot on left of blue ring
    ]
    for idx_b, (ri, x_frac, b_col) in enumerate(bauble_specs):
        rg = ring_geoms[min(ri, len(ring_geoms) - 1)]
        bx = rg["cx"] + (rg["rx_r"] * x_frac if x_frac > 0 else rg["rx_l"] * x_frac)
        by = rg["cy"] + rg["ry"] * float(rng.uniform(0.05, 0.45))
        dr = max(13.5, min(W, H) * float(rng.uniform(0.016, 0.020)))
        td0 = max(rg["t_done"], t_loops_end - 0.20 + idx_b * 0.10)
        pt_d = np.array([[bx, by], [bx + 1.5, by + 1.0]], dtype=np.float64)
        front_canvas.add_stroke_group([(pt_d, dr, td0, td0 + 0.14, False)], b_col, "airbrush", rng, contrast_shadow=0.0)

    return reserved_boxes


def draw_freehand_music_note_trail(
    canvas: TimedDoodleCanvas,
    spine: dict,
    t0: float,
    t1: float,
    rng: np.random.Generator,
) -> None:
    """Loose rising trail of glowing white hand-drawn music notes + crooked asterisks (ref_4_notes)."""
    W, H = canvas.W, canvas.H
    bx0, by0, bx1, _ = spine["box_px"]
    go_right = (W - bx1) >= bx0
    dir_x = 1.0 if go_right else -1.0
    start_x = spine["head_cx"] + dir_x * max(48.0, (bx1 - bx0) * 0.28)
    start_y = max(160.0, by0 + 40.0)

    n_notes = 6
    dt = (t1 - t0) / n_notes
    for i in range(n_notes):
        u = i / max(1.0, float(n_notes - 1))
        nx = float(np.clip(start_x + dir_x * (28.0 + 130.0 * u) + 22.0 * math.sin(u * 4.2), W * 0.12, W * 0.88))
        ny = float(np.clip(start_y - 45.0 - u * max(120.0, start_y - H * 0.14), H * 0.115, H - 180.0))
        sz = max(18.0, min(W, H) * float(rng.uniform(0.022, 0.032)))
        ts0 = t0 + i * dt
        ts1 = ts0 + dt * 1.05
        rad_n = max(2.0, sz * 0.10)

        if i % 2 == 0:
            # Single eighth note: scribbled oval head + crooked stem + waving flag
            head_pts = [(nx - sz * 0.2 + math.cos(a) * sz * 0.26, ny + sz * 0.45 + math.sin(a) * sz * 0.18) for a in np.linspace(0, math.pi * 2.3, 14)]
            stem_pts = [(nx + sz * 0.04, ny + sz * 0.42), (nx + sz * 0.08, ny - sz * 0.72)]
            flag_pts = [(nx + sz * 0.08, ny - sz * 0.72), (nx + sz * 0.42, ny - sz * 0.44), (nx + sz * 0.34, ny - sz * 0.08)]
            canvas.add_stroke_group(
                [
                    (humanize_stroke(head_pts, rng, 1.0, 0.8), rad_n * 1.25, ts0, ts0 + (ts1 - ts0) * 0.4, False),
                    (humanize_stroke(stem_pts, rng, 1.1, 1.2, False), rad_n, ts0 + (ts1 - ts0) * 0.35, ts0 + (ts1 - ts0) * 0.7, True),
                    (humanize_stroke(flag_pts, rng, 1.2, 1.0), rad_n, ts0 + (ts1 - ts0) * 0.68, ts1, True),
                ],
                WHITE,
                "marker",
                rng,
            )
        else:
            # Beamed double note
            h1 = [(nx - sz * 0.46 + math.cos(a) * sz * 0.23, ny + sz * 0.52 + math.sin(a) * sz * 0.16) for a in np.linspace(0, math.pi * 2.2, 13)]
            h2 = [(nx + sz * 0.36 + math.cos(a) * sz * 0.23, ny + sz * 0.36 + math.sin(a) * sz * 0.16) for a in np.linspace(0, math.pi * 2.2, 13)]
            s1 = [(nx - sz * 0.24, ny + sz * 0.48), (nx - sz * 0.20, ny - sz * 0.58)]
            s2 = [(nx + sz * 0.56, ny + sz * 0.32), (nx + sz * 0.60, ny - sz * 0.74)]
            beam = [(nx - sz * 0.22, ny - sz * 0.56), (nx + sz * 0.62, ny - sz * 0.74)]
            canvas.add_stroke_group(
                [
                    (humanize_stroke(h1, rng, 1.0, 0.7), rad_n * 1.2, ts0, ts0 + (ts1 - ts0) * 0.25, False),
                    (humanize_stroke(s1, rng, 1.0, 1.0, False), rad_n, ts0 + (ts1 - ts0) * 0.22, ts0 + (ts1 - ts0) * 0.48, True),
                    (humanize_stroke(beam, rng, 1.1, 1.0, False), rad_n * 1.4, ts0 + (ts1 - ts0) * 0.45, ts0 + (ts1 - ts0) * 0.68, True),
                    (humanize_stroke(s2, rng, 1.0, 1.0, False), rad_n, ts0 + (ts1 - ts0) * 0.65, ts0 + (ts1 - ts0) * 0.85, True),
                    (humanize_stroke(h2, rng, 1.0, 0.7), rad_n * 1.2, ts0 + (ts1 - ts0) * 0.82, ts1, False),
                ],
                WHITE,
                "marker",
                rng,
            )


# ---------------------------------------------------------------------------
# Smart Open-Space Layout Planner (Finds Clean Negative Space, Avoids Face & Watermark)
# ---------------------------------------------------------------------------

def find_clean_spot(
    bg_rgb: np.ndarray,
    fg_alpha: np.ndarray,
    box_w_px: float,
    box_h_px: float,
    region_norm: tuple[float, float, float, float] = (0.04, 0.05, 0.96, 0.95),
    avoid_left_watermark: bool = True,
    occupied_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[float, float]:
    """Find cleanest negative-space center (cx, cy) avoiding the face, subject body, and Douyin watermark band."""
    H, W, _ = bg_rgb.shape
    lw = 120
    lh = max(60, int(round(H * lw / W)))
    small_gray = cv2.cvtColor(cv2.resize(bg_rgb, (lw, lh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = np.abs(cv2.Sobel(small_gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(small_gray, cv2.CV_32F, 0, 1, ksize=3))
    busy = cv2.GaussianBlur(gx + gy, (0, 0), 1.8)
    busy = np.clip(busy / (float(np.percentile(busy, 92)) + 1e-5), 0.0, 1.2)

    subj_s = (cv2.resize(fg_alpha, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
    # Extra-heavy penalty on head/face zone (top 30% of subject)
    ys_fg, _ = np.where(subj_s > 0.15)
    face_s = np.zeros_like(subj_s)
    if len(ys_fg) > 0:
        fy0, fy1 = int(ys_fg.min()), int(ys_fg.min() + max(4, (ys_fg.max() - ys_fg.min()) * 0.28))
        face_s[fy0:fy1, :] = subj_s[fy0:fy1, :] * 12.0

    occ_s = np.zeros_like(subj_s)
    if avoid_left_watermark:
        # Douyin middle-left moving watermark danger zone: x in [0..0.44], y in [0.42..0.55]
        occ_s[int(lh * 0.42) : int(lh * 0.55), 0 : int(lw * 0.44)] = 2.5
    if occupied_boxes:
        for ox0, oy0, ox1, oy1 in occupied_boxes:
            sx0 = max(0, int(ox0 * lw / W))
            sy0 = max(0, int(oy0 * lh / H))
            sx1 = min(lw, int(math.ceil(ox1 * lw / W)))
            sy1 = min(lh, int(math.ceil(oy1 * lh / H)))
            occ_s[sy0:sy1, sx0:sx1] = 4.0

    cost_map = busy * 0.85 + subj_s * 4.8 + face_s + occ_s
    integ = cv2.integral(cost_map.astype(np.float64))

    bw = max(2, min(lw - 4, int(round(box_w_px * lw / W))))
    bh = max(2, min(lh - 4, int(round(box_h_px * lh / H))))
    # Enforce 9.5% zoom-safe outer card margin on all four edges of the candidate box!
    rx0 = max(0.095, region_norm[0])
    ry0 = max(0.090, region_norm[1])
    rx1 = min(0.905, region_norm[2])
    ry1 = min(0.910, region_norm[3])

    best_xy = (W * 0.5, H * 0.20)
    best_cost = 1e12
    x_min_i = max(1, int(round(rx0 * lw)))
    x_max_i = max(x_min_i + 1, min(lw - bw - 1, int(round(rx1 * lw)) - bw))
    y_min_i = max(1, int(round(ry0 * lh)))
    y_max_i = max(y_min_i + 1, min(lh - bh - 1, int(round(ry1 * lh)) - bh))

    for y in range(y_min_i, y_max_i + 1, 2):
        cy_n = (y + bh * 0.5) / lh
        for x in range(x_min_i, x_max_i + 1, 2):
            cx_n = (x + bw * 0.5) / lw
            area = float(bw * bh)
            c = (integ[y + bh, x + bw] - integ[y, x + bw] - integ[y + bh, x] + integ[y, x]) / area
            if c < best_cost:
                best_cost = c
                best_xy = (cx_n * W, cy_n * H)
    return best_xy


# ---------------------------------------------------------------------------
# High-Level 3D Scene Builder: Populates Back & Front Timed Doodle Canvases
# ---------------------------------------------------------------------------

def draw_freehand_holly_corner(
    canvas: TimedDoodleCanvas,
    cx: float,
    cy: float,
    size: float,
    t0: float,
    t1: float,
    rng: np.random.Generator,
) -> None:
    """Cute hand-drawn Christmas holly sprig (2 waxy green holly leaves + veins + 3 plump red berries)."""
    leaf_polys: list[tuple[np.ndarray, float, float]] = []
    vein_strokes: list[tuple[np.ndarray, float, float, float, bool]] = []
    # Two leaves fanning cleanly along the top and left border directions from the top-left corner
    leaf_angles = [math.radians(14.0), math.radians(76.0)]
    for li, ang in enumerate(leaf_angles):
        ca, sa = math.cos(ang), math.sin(ang)
        L = size * float(rng.uniform(0.95, 1.08))
        W_l = L * 0.36
        # Scalloped holly leaf silhouette in local (along, perp) coordinates
        local_pts = [
            (3.0, 0.0),
            (L * 0.26, -W_l * 0.88),
            (L * 0.44, -W_l * 0.56),
            (L * 0.62, -W_l * 0.96),
            (L * 0.80, -W_l * 0.48),
            (L * 1.02, 0.0),
            (L * 0.80, W_l * 0.48),
            (L * 0.62, W_l * 0.96),
            (L * 0.44, W_l * 0.56),
            (L * 0.26, W_l * 0.88),
        ]
        world_pts = np.array(
            [[cx + ux * ca - uy * sa + float(rng.normal(0, 0.6)), cy + ux * sa + uy * ca + float(rng.normal(0, 0.6))] for ux, uy in local_pts],
            dtype=np.float64,
        )
        tl0 = t0 + li * (t1 - t0) * 0.28
        tl1 = tl0 + (t1 - t0) * 0.32
        leaf_polys.append((world_pts, tl0, tl1))
        vein = humanize_stroke([(cx + 4.0 * ca, cy + 4.0 * sa), (cx + L * 0.82 * ca, cy + L * 0.82 * sa)], rng, 0.7, 0.8, False)
        vein_strokes.append((vein, max(1.0, size * 0.022), tl0 + 0.06, tl1 + 0.04, True))

    canvas.add_stroke_group([], "#3AB54B", "marker", rng, opacity=0.97, contrast_shadow=0.0, filled_polys=leaf_polys)
    canvas.add_stroke_group(vein_strokes, "#A4F5AA", "marker", rng, opacity=0.90, contrast_shadow=0.0)

    # 3 plump berry-red dots clustered at the corner base
    b_r = max(6.2, size * 0.13)
    berry_offsets = [(4.5, 4.5), (17.0, 5.0), (5.2, 17.0)]
    b_strokes: list[tuple[np.ndarray, float, float, float, bool]] = []
    hi_strokes: list[tuple[np.ndarray, float, float, float, bool]] = []
    for bi, (ox, oy) in enumerate(berry_offsets):
        bx, by = cx + ox, cy + oy
        tb0 = t0 + (t1 - t0) * (0.62 + bi * 0.11)
        pt = np.array([[bx, by], [bx + 1.0, by + 0.8]], dtype=np.float64)
        b_strokes.append((pt, b_r * float(rng.uniform(0.94, 1.08)), tb0, tb0 + 0.09, False))
        pt_hi = np.array([[bx - b_r * 0.26, by - b_r * 0.26], [bx - b_r * 0.20, by - b_r * 0.20]], dtype=np.float64)
        hi_strokes.append((pt_hi, max(1.3, b_r * 0.24), tb0 + 0.04, tb0 + 0.10, False))

    canvas.add_stroke_group(b_strokes, "#F44354", "marker", rng, opacity=0.99, contrast_shadow=0.0)
    canvas.add_stroke_group(hi_strokes, "#FFFFFF", "marker", rng, opacity=0.92, contrast_shadow=0.0)


def draw_freehand_candy_cane(
    canvas: TimedDoodleCanvas,
    cx: float,
    cy: float,
    height: float,
    tilt_deg: float,
    t0: float,
    t1: float,
    rng: np.random.Generator,
) -> None:
    """Cute hand-drawn J-hook red-and-white striped candy cane with a tiny green bow."""
    ang = math.radians(tilt_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    def to_world(lx: float, ly: float) -> tuple[float, float]:
        return (cx + lx * ca - ly * sa, cy + lx * sa + ly * ca)

    hook_r = height * 0.22
    stem_h = height * 0.68
    # Build cane centerline from bottom of stem up into the J-hook curving left
    backbone_local: list[tuple[float, float]] = []
    for u in np.linspace(0.0, 1.0, 14):
        backbone_local.append((hook_r * 0.45, stem_h * 0.5 - u * stem_h))
    top_y = -stem_h * 0.5
    hook_cx = -hook_r * 0.55
    for a in np.linspace(0.0, math.pi * 1.06, 12)[1:]:
        backbone_local.append((hook_cx + math.cos(a) * hook_r, top_y - math.sin(a) * hook_r))

    backbone_world = humanize_stroke([to_world(x, y) for x, y in backbone_local], rng, wobble_px=0.9, bow_px=0.8, smooth_corners=True)
    cane_rad = max(4.2, height * 0.084)
    t_mid = t0 + (t1 - t0) * 0.52
    canvas.add_stroke_group([(backbone_world, cane_rad, t0, t_mid, False)], "#FFFFFF", "marker", rng, opacity=0.98, contrast_shadow=0.0)

    # 5 diagonal berry-red marker candy stripes across the cane
    red_stripes: list[tuple[np.ndarray, float, float, float, bool]] = []
    n_bb = len(backbone_world)
    stripe_fracs = [0.12, 0.30, 0.48, 0.68, 0.86]
    for si, sf in enumerate(stripe_fracs):
        bi = min(n_bb - 2, max(1, int(round(sf * (n_bb - 1)))))
        px, py = float(backbone_world[bi, 0]), float(backbone_world[bi, 1])
        tx_v = float(backbone_world[bi + 1, 0] - backbone_world[bi - 1, 0])
        ty_v = float(backbone_world[bi + 1, 1] - backbone_world[bi - 1, 1])
        t_norm = max(1e-4, math.hypot(tx_v, ty_v))
        tx_v, ty_v = tx_v / t_norm, ty_v / t_norm
        nx_v, ny_v = -ty_v, tx_v
        dx = (nx_v * 0.80 + tx_v * 0.45) * (cane_rad * 0.82)
        dy = (ny_v * 0.80 + ty_v * 0.45) * (cane_rad * 0.82)
        seg = np.array([[px - dx, py - dy], [px + dx, py + dy]], dtype=np.float64)
        ts0 = t_mid + (t1 - t_mid) * (si / float(len(stripe_fracs) + 1))
        red_stripes.append((seg, max(2.2, cane_rad * 0.54), ts0, ts0 + 0.08, False))

    canvas.add_stroke_group(red_stripes, "#F24253", "marker", rng, opacity=0.99, contrast_shadow=0.0)

    # Tiny cute pine-green ribbon bow on the cane stem
    bow_x, bow_y = to_world(hook_r * 0.45, stem_h * 0.04)
    bw = cane_rad * 2.15
    bow1 = humanize_stroke([(bow_x - bw, bow_y - bw * 0.45), (bow_x, bow_y), (bow_x + bw, bow_y + bw * 0.45)], rng, 0.5, 0.4, True)
    bow2 = humanize_stroke([(bow_x - bw * 0.9, bow_y + bw * 0.5), (bow_x, bow_y), (bow_x + bw * 0.9, bow_y - bw * 0.5)], rng, 0.5, 0.4, True)
    tb_bow = t1 - 0.10
    canvas.add_stroke_group(
        [(bow1, max(1.6, cane_rad * 0.40), tb_bow, t1, True), (bow2, max(1.6, cane_rad * 0.40), tb_bow + 0.02, t1, True)],
        "#3CC24E",
        "marker",
        rng,
        opacity=0.97,
        contrast_shadow=0.0,
    )


def build_christmas_border_canvas(
    poster_w: int,
    poster_h: int,
    bg_card_rgb: np.ndarray | None = None,
    border_style: str = "garland",
    seed: int = 1225,
    time_scale: float = 1.0,
) -> TimedDoodleCanvas:
    """Build an airy, authentic hand-drawn 1.0x front 3D Christmas border frame (`plateBorder`):
    1. Loose 4-stroke wobbly snow-white wax-crayon inner frame (`24px` inset, sketchy corner gaps);
    2. Top draped warm Christmas fairy-light cord with 7 glowing pastel bulbs lighting up one-by-one;
    3. 4 asymmetric cute miniature corner stickers:
       - Top-Left: 2 scalloped green holly leaves + 3 plump red berries
       - Top-Right: Warm glowing yellow Christmas star duo
       - Bottom-Left: Mini lacy white hand-drawn snowflake + pastel dots
       - Bottom-Right: Cute tilted red-and-white striped candy cane with green bow!"""
    W, H = int(poster_w), int(poster_h)
    cv = TimedDoodleCanvas(W, H, bg_ref_rgb=bg_card_rgb)
    if border_style in ("off", "none", "false", ""):
        return cv

    rng = np.random.default_rng(seed + 77)
    ts = max(0.55, float(time_scale))
    m = 28.0

    # 1) 4-Edge Airy Hand-Sketched Snow-White Wax-Crayon Frame Lines (with natural corner breathing gaps for corner motifs!)
    frame_rad = max(1.65, min(W, H) * 0.0020)
    edges_spec = [
        # Top edge (between top-left holly and top-right stars)
        ([(m + 76.0 + (W - 2 * m - 140.0) * u, m + float(rng.normal(0.0, 1.1))) for u in np.linspace(0.0, 1.0, 14)], 0.08 * ts, 0.34 * ts),
        # Right edge (between top-right stars and bottom-right candy cane)
        ([(W - m + float(rng.normal(0.0, 1.1)), m + 60.0 + (H - 2 * m - 152.0) * u) for u in np.linspace(0.0, 1.0, 18)], 0.28 * ts, 0.58 * ts),
        # Bottom edge (between bottom-right candy cane and bottom-left mini snowflake)
        ([(W - m - 84.0 - (W - 2 * m - 152.0) * u, H - m + float(rng.normal(0.0, 1.1))) for u in np.linspace(0.0, 1.0, 14)], 0.52 * ts, 0.78 * ts),
        # Left edge (between bottom-left mini snowflake and top-left holly)
        ([(m + float(rng.normal(0.0, 1.1)), H - m - 68.0 - (H - 2 * m - 144.0) * u) for u in np.linspace(0.0, 1.0, 18)], 0.72 * ts, 0.98 * ts),
    ]
    frame_strokes: list[tuple[np.ndarray, float, float, float, bool]] = []
    for pts_raw, te0, te1 in edges_spec:
        curve_e = humanize_stroke(pts_raw, rng, wobble_px=1.6, bow_px=1.8, smooth_corners=True)
        frame_strokes.append((curve_e, frame_rad, te0, te1, True))
    cv.add_stroke_group(frame_strokes, "#FFFDF8", "crayon", rng, opacity=0.90, contrast_shadow=0.0)

    # 2) Top Draped Hand-Drawn Fairy-Light String (3 gentle swags + 7 warm glowing pastel bulbs!)
    n_swags = 3
    swag_x0 = m + 74.0
    swag_x1 = W - m - 62.0
    swag_w = (swag_x1 - swag_x0) / n_swags
    wire_strokes: list[tuple[np.ndarray, float, float, float, bool]] = []
    socket_strokes: list[tuple[np.ndarray, float, float, float, bool]] = []
    bulbs: list[tuple[float, float, str, float]] = []
    bulb_palette = ["#FFE96B", "#F45363", "#4FD060", "#FFE96B", "#6EB4FA", "#F47EAB", "#FFE96B"]
    b_counter = 0

    for si in range(n_swags):
        sx_a = swag_x0 + si * swag_w
        sx_b = sx_a + swag_w
        sag = float(rng.uniform(25.0, 34.0))
        w_pts = []
        for k in range(13):
            u = k / 12.0
            wx = sx_a + (sx_b - sx_a) * u
            wy = m + 1.5 + math.sin(u * math.pi) * sag
            w_pts.append((wx, wy))
        w_curve = humanize_stroke(w_pts, rng, wobble_px=1.0, bow_px=1.0, smooth_corners=True)
        tw0 = (0.20 + si * 0.16) * ts
        tw1 = tw0 + 0.18 * ts
        wire_strokes.append((w_curve, max(1.2, min(W, H) * 0.0014), tw0, tw1, True))

        u_positions = (0.30, 0.72) if si != 1 else (0.24, 0.52, 0.80)
        for bu in u_positions:
            bi = int(round(bu * (len(w_curve) - 1)))
            bx_w, by_w = float(w_curve[bi, 0]), float(w_curve[bi, 1])
            b_col = bulb_palette[b_counter % len(bulb_palette)]
            b_counter += 1
            tb_on = tw0 + (tw1 - tw0) * bu + 0.08 * ts
            sock_seg = np.array([[bx_w, by_w], [bx_w, by_w + 5.5]], dtype=np.float64)
            socket_strokes.append((sock_seg, 1.5, tb_on - 0.03 * ts, tb_on + 0.02 * ts, False))
            bulbs.append((bx_w, by_w + 11.5, b_col, tb_on))

    cv.add_stroke_group(wire_strokes, "#FFF9EA", "marker", rng, opacity=0.84, contrast_shadow=0.0)
    cv.add_stroke_group(socket_strokes, "#3BB84C", "marker", rng, opacity=0.92, contrast_shadow=0.0)
    for bx, by, b_col, tb0 in bulbs:
        b_rad = max(7.2, min(W, H) * float(rng.uniform(0.0082, 0.0102)))
        pt_b = np.array([[bx, by - 1.2], [bx + 0.6, by + 2.2]], dtype=np.float64)
        # Soft warm bloom halo + solid bright marker bulb core so bulbs pop over both dark & bright backgrounds!
        cv.add_stroke_group([(pt_b, b_rad * 1.25, tb0, tb0 + 0.12 * ts, False)], b_col, "glow_star", rng, opacity=0.82, contrast_shadow=0.0)
        cv.add_stroke_group([(pt_b, b_rad * 0.68, tb0 + 0.02 * ts, tb0 + 0.12 * ts, False)], b_col, "marker", rng, opacity=0.96, contrast_shadow=0.0)

    # 3) 4 Cute Asymmetric Hand-Drawn Corner Christmas Stickers (safely inside 26px rounded corners)!
    # Top-Left: Holly leaves + 3 red berries
    draw_freehand_holly_corner(cv, m + 1.0, m + 1.0, min(W, H) * 0.070, 0.16 * ts, 0.52 * ts, rng)

    # Top-Right: Warm glowing yellow star + tiny baby star
    draw_freehand_glowing_star(cv, W - m - 14.0, m + 14.0, min(W, H) * 0.026, "#FFF07C", 0.36 * ts, 0.58 * ts, rng)
    draw_freehand_glowing_star(cv, W - m - 44.0, m + 34.0, min(W, H) * 0.014, "#FFF5A8", 0.52 * ts, 0.68 * ts, rng)

    # Bottom-Left: Delicate mini lacy white snowflake + 2 pastel crayon dots
    draw_freehand_crooked_snowflake(cv, m + 20.0, H - m - 20.0, min(W, H) * 0.027, WHITE, "fluffy", 0.68 * ts, 0.94 * ts, rng, with_ticks=True)
    dot_bl1 = np.array([[m + 54.0, H - m - 6.0], [m + 55.0, H - m - 5.5]], dtype=np.float64)
    dot_bl2 = np.array([[m + 7.0, H - m - 54.0], [m + 8.0, H - m - 53.5]], dtype=np.float64)
    cv.add_stroke_group([(dot_bl1, 5.2, 0.90 * ts, 0.98 * ts, False)], "#F279A6", "airbrush", rng, contrast_shadow=0.0)
    cv.add_stroke_group([(dot_bl2, 4.8, 0.94 * ts, 1.02 * ts, False)], "#72B2F4", "airbrush", rng, contrast_shadow=0.0)

    # Bottom-Right: Cute tilted red-and-white striped candy cane with tiny green bow!
    draw_freehand_candy_cane(cv, W - m - 22.0, H - m - 32.0, min(W, H) * 0.078, -18.0, 0.62 * ts, 1.05 * ts, rng)

    return cv


def build_christmas_doodle_planes(
    bg_card_rgb: np.ndarray,
    hero_fg_rgba: np.ndarray,
    doodle_style: str,
    title_text: str,
    note_text: str,
    extras: list[str],
    seed: int = 1225,
    time_scale: float = 1.0,
) -> tuple[TimedDoodleCanvas, TimedDoodleCanvas, str]:
    """Build (back_doodle_canvas, front_doodle_canvas, resolved_style) with authentic freehand strokes
    and sequential drawing timestamps."""
    H, W, _ = bg_card_rgb.shape
    fg_alpha = hero_fg_rgba[:, :, 3]
    spine = analyze_subject_spine(fg_alpha)
    bx0, by0, bx1, by1 = spine["box_px"]
    sw_norm = (bx1 - bx0) / float(W)
    top_norm = by0 / float(H)

    style = doodle_style
    if style == "auto":
        # Prefer signature human_tree whenever torso + side room exist; use starry_notes for ultra-tight headshots
        if sw_norm > 0.78 and top_norm < 0.14:
            style = "starry_notes"
        else:
            style = "human_tree"

    rng = np.random.default_rng(seed)
    back_cv = TimedDoodleCanvas(W, H, bg_ref_rgb=bg_card_rgb)
    front_cv = TimedDoodleCanvas(W, H, bg_ref_rgb=bg_card_rgb)
    occupied: list[tuple[int, int, int, int]] = []

    ts = max(0.55, float(time_scale))

    # 1) Main look strokes (0.18s -> 2.35s * ts)
    if style in ("human_tree", "rings"):
        ring_boxes = draw_human_christmas_tree_or_rings(
            back_cv, front_cv, spine,
            conical_tree=(style == "human_tree"),
            t_start=0.18 * ts,
            t_end=2.32 * ts,
            rng=rng,
        )
        occupied.extend(ring_boxes)

    elif style == "starry_notes":
        for si in range(6):
            sr = max(22.0, min(W, H) * float(rng.uniform(0.024, 0.044)))
            spot = find_clean_spot(bg_card_rgb, fg_alpha, sr * 2.4, sr * 2.4, region_norm=(0.08, 0.06, 0.92, 0.62), occupied_boxes=occupied)
            target_cv = back_cv if (si % 2 == 0) else front_cv
            t_s0 = (0.20 + si * 0.18) * ts
            draw_freehand_glowing_star(target_cv, spot[0], spot[1], sr, "#FFF07C", t_s0, t_s0 + 0.26 * ts, rng)
            occupied.append((int(spot[0] - sr * 1.6), int(spot[1] - sr * 1.6), int(spot[0] + sr * 1.6), int(spot[1] + sr * 1.6)))
        draw_freehand_music_note_trail(front_cv, spine, 0.75 * ts, 2.15 * ts, rng)

    else:  # "snowfall_confetti"
        for si in range(3):
            col_sf = (ICE_BLUE, PINE_GREEN, WHITE)[si % 3]
            sr = max(28.0, min(W, H) * float(rng.uniform(0.036, 0.048)))
            spot = find_clean_spot(bg_card_rgb, fg_alpha, sr * 2.5, sr * 2.5, region_norm=(0.08, 0.08, 0.92, 0.88), occupied_boxes=occupied)
            t_s0 = (0.30 + si * 0.25) * ts
            draw_freehand_crooked_snowflake(front_cv if si != 1 else back_cv, spot[0], spot[1], sr, col_sf, "crayon" if col_sf != WHITE else "cotton", t_s0, t_s0 + 0.30 * ts, rng)
            occupied.append((int(spot[0] - sr * 1.6), int(spot[1] - sr * 1.6), int(spot[0] + sr * 1.6), int(spot[1] + sr * 1.6)))
        for di in range(8):
            dr = max(9.0, min(W, H) * float(rng.uniform(0.011, 0.016)))
            spot = find_clean_spot(bg_card_rgb, fg_alpha, dr * 3.0, dr * 3.0, region_norm=(0.06, 0.06, 0.94, 0.92), occupied_boxes=occupied)
            pt_d = np.array([[spot[0], spot[1]], [spot[0] + 1.4, spot[1] + 1.0]], dtype=np.float64)
            td0 = (0.55 + di * 0.14) * ts
            front_cv.add_stroke_group([(pt_d, dr, td0, td0 + 0.14 * ts, False)], BAUBLE_COLORS[di % len(BAUBLE_COLORS)], "airbrush", rng)
            occupied.append((int(spot[0] - dr * 2.2), int(spot[1] - dr * 2.2), int(spot[0] + dr * 2.2), int(spot[1] + dr * 2.2)))

    if "santa_hat" in extras and style != "human_tree":
        hat_w = max(120.0, (bx1 - bx0) * 0.38)
        hc_x, hc_y = spine["head_cx"], max(65.0, spine["head_top_y"] + 8.0)
        hw, hh = hat_w * 0.5, hat_w * 0.62
        scrib = [(hc_x + (-hw * 0.75 * (1 - (k / 9.0) * 0.8) if k % 2 == 0 else hw * 0.72 * (1 - (k / 9.0) * 0.45)), hc_y + hh * 0.18 - (k / 9.0) * (hh * 0.90)) for k in range(10)]
        front_cv.add_stroke_group([(humanize_stroke(scrib, rng, 2.0, 1.8), max(4.0, hat_w * 0.045), 0.35 * ts, 0.95 * ts, True)], BERRY_RED, "crayon", rng)
        brim = [(hc_x - hw * 0.9 + (k / 12.0) * hw * 1.8, hc_y + hh * 0.22 + ((-1) ** k) * hh * 0.07) for k in range(13)]
        front_cv.add_stroke_group([(humanize_stroke(brim, rng, 1.8, 1.4), max(5.0, hat_w * 0.055), 0.95 * ts, 1.30 * ts, True)], WHITE, "cotton", rng)

    # 2) ONE Restraint Handwritten Greeting (exact reference rhythm: "Merry\nChristmas" in thin sky-blue/white crayon in open upper/side space!)
    primary_phrase = title_text.strip()
    if primary_phrase and "\n" not in primary_phrase and " " in primary_phrase and len(primary_phrase) >= 10:
        # Stack 2 words naturally like "Merry\nChristmas" in the reference!
        parts = primary_phrase.split(None, 1)
        primary_phrase = parts[0] + "\n" + parts[1]

    if primary_phrase:
        is_cn_title = has_cjk(primary_phrase)
        t_px = min(W, H) * (0.066 if is_cn_title else 0.056)
        n_lns = max(1, len(primary_phrase.split("\n")))
        max_ln_len = max(len(s) for s in primary_phrase.split("\n"))
        est_w = min(W * 0.42, max(160.0, max_ln_len * t_px * (1.02 if is_cn_title else 0.62)))
        est_h = t_px * 1.32 * n_lns
        t_spot = find_clean_spot(bg_card_rgb, fg_alpha, est_w, est_h, region_norm=(0.11, 0.09, 0.89, 0.33), occupied_boxes=occupied)
        # Inspect local background brightness at t_spot: sky-blue crayon (#69ABEF) on light backgrounds, luminous icy-sky (#9AC9FF) or white on dark leaves!
        sx_i, sy_i = int(np.clip(t_spot[0], 20, W - 21)), int(np.clip(t_spot[1], 20, H - 21))
        patch_lum = float(bg_card_rgb[max(0, sy_i - 40) : min(H, sy_i + 40), max(0, sx_i - 60) : min(W, sx_i + 60)].mean()) / 255.0
        title_col = "#68A9EE" if patch_lum > 0.62 else ("#9ECBFF" if not is_cn_title else "#FFFFFF")
        tb = front_cv.add_handwritten_phrase(
            primary_phrase,
            center_xy=t_spot,
            px_size=t_px,
            font_key="cn" if is_cn_title else "kid",
            brush="chalk" if is_cn_title else "crayon",
            color=title_col,
            t_start=0.85 * ts,
            t_end=2.45 * ts,
            rng=rng,
            rot_deg=float(rng.uniform(-2.5, 4.5)),
            kid_mixed_case=False,
            jitter=1.10,
            max_width_px=W * 0.42,
        )
        occupied.append(tb)

    # Optional secondary note ONLY when explicitly provided (kept empty by default for reference-level clean restraint!)
    if note_text.strip():
        is_cn_note = has_cjk(note_text)
        n_lines = max(1, len([s for s in note_text.split("\n") if s.strip()]))
        n_px = min(W, H) * (0.048 if is_cn_note else 0.044)
        est_nw = min(W * 0.44, max(150.0, max(len(s) for s in note_text.split("\n")) * n_px * (0.98 if is_cn_note else 0.58)))
        est_nh = n_px * 1.28 * n_lines
        n_spot = find_clean_spot(bg_card_rgb, fg_alpha, est_nw, est_nh, region_norm=(0.14, 0.22, 0.88, 0.90), avoid_left_watermark=True, occupied_boxes=occupied)
        raw_lns = [s for s in note_text.split("\n") if s.strip()]
        line_cols = [WHITE if s.strip() in ("&", "+", "and", "~") else "#9ECBFF" for s in raw_lns]
        front_cv.add_handwritten_phrase(
            note_text.strip(),
            center_xy=n_spot,
            px_size=n_px,
            font_key="cn" if is_cn_note else "kid",
            brush="chalk" if is_cn_note else "crayon",
            color=line_cols if not is_cn_note else WHITE,
            t_start=1.80 * ts,
            t_end=2.90 * ts,
            rng=rng,
            rot_deg=float(rng.uniform(-3.8, 3.5)),
            jitter=1.08,
            max_width_px=W * 0.44,
        )

    return back_cv, front_cv, style
