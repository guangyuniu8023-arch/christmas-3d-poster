#!/usr/bin/env python3
"""Procedural luxury Christmas showcase assets, 3D multi-depth snowfall & golden bokeh,
champagne-gold foil typography finish, and boutique glass window ornaments (100% offline)."""
from __future__ import annotations

import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HOLIDAY_THEMES: dict[str, dict] = {
    "cozy-dark": {
        "c0": (17.0, 25.0, 36.0),     # Cozy winter night studio core
        "c1": (8.0, 12.0, 19.0),      # Deep midnight slate mid
        "c2": (3.0, 5.0, 9.0),        # Obsidian night edge
        "accent": "#8CC4FF",
        "secondary": "#EC74A4",
        "rim_outer": (238, 246, 255, 205),
        "rim_inner": (255, 255, 255, 245),
        "frame_rgb": (240, 246, 255),
        "bokeh_warm": (255, 248, 224),
        "bokeh_alt": (222, 238, 255),
        "wm_rgb": (235, 242, 252),
        "wm_alpha": 72,
        "css_bg": "radial-gradient(circle at 50% 44%, #131d2b 0%, #080c14 56%, #030509 100%)",
        "is_light": False,
    },
    "pine-gold": {
        "c0": (18.0, 44.0, 33.0),
        "c1": (8.0, 21.0, 16.0),
        "c2": (3.0, 9.0, 7.0),
        "accent": "#94C8FF",
        "secondary": "#EC74A4",
        "rim_outer": (255, 236, 188, 225),
        "rim_inner": (255, 252, 244, 250),
        "frame_rgb": (255, 246, 224),
        "bokeh_warm": (255, 242, 198),
        "bokeh_alt": (235, 248, 255),
        "wm_rgb": (244, 246, 238),
        "wm_alpha": 72,
        "css_bg": "radial-gradient(circle at 50% 44%, #143024 0%, #081611 56%, #030907 100%)",
        "is_light": False,
    },
    "velvet-burgundy": {
        "c0": (44.0, 14.0, 22.0),
        "c1": (18.0, 6.0, 10.0),
        "c2": (6.0, 2.0, 4.0),
        "accent": "#F59AB5",
        "secondary": "#4AC459",
        "rim_outer": (255, 236, 242, 205),
        "rim_inner": (255, 252, 254, 245),
        "frame_rgb": (255, 236, 242),
        "bokeh_warm": (255, 236, 210),
        "bokeh_alt": (255, 220, 232),
        "wm_rgb": (250, 232, 236),
        "wm_alpha": 72,
        "css_bg": "radial-gradient(circle at 50% 44%, #300f18 0%, #140509 56%, #060204 100%)",
        "is_light": False,
    },
    "snow-silver": {
        "c0": (246.0, 248.0, 252.0),
        "c1": (228.0, 234.0, 243.0),
        "c2": (204.0, 214.0, 228.0),
        "accent": "#68A9EE",
        "secondary": "#EC74A4",
        "rim_outer": (165, 184, 208, 175),
        "rim_inner": (255, 255, 255, 255),
        "frame_rgb": (255, 255, 255),
        "bokeh_warm": (255, 255, 255),
        "bokeh_alt": (225, 238, 255),
        "wm_rgb": (36, 44, 58),
        "wm_alpha": 76,
        "css_bg": "radial-gradient(ellipse 85% 78% at 50% 42%, #F6F8FC 0%, #E4EAF3 52%, #CCD6E5 100%)",
        "is_light": True,
    },
}

THEME_ALIASES = {
    "dark": "cozy-dark",
    "apple-gray": "snow-silver",
    "pine": "pine-gold",
    "burgundy": "velvet-burgundy",
    "crimson": "velvet-burgundy",
    "silver": "snow-silver",
    "snow-white": "snow-silver",
}


def normalize_holiday_theme(raw: str) -> str:
    s = str(raw or "pine-gold").strip().lower()
    s = THEME_ALIASES.get(s, s)
    if s not in HOLIDAY_THEMES:
        raise ValueError(f"stage_theme must be one of {sorted(HOLIDAY_THEMES.keys())} (or 'dark'/'apple-gray').")
    return s


def to_premult_u8(rgba: np.ndarray) -> np.ndarray:
    arr = rgba.astype(np.uint16)
    a = arr[:, :, 3:4]
    out = np.empty_like(rgba, dtype=np.uint8)
    out[:, :, :3] = ((arr[:, :, :3] * a + 127) // 255).astype(np.uint8)
    out[:, :, 3:4] = rgba[:, :, 3:4]
    return out


def apply_gold_foil_finish(glyph_im: Image.Image) -> Image.Image:
    """Transform a white/colored supersampled headline sprite into a rich 18k champagne-gold foil finish
    while preserving its soft drop shadow underneath."""
    arr = np.array(glyph_im.convert("RGBA"), dtype=np.float32)
    h, w, _ = arr.shape
    if h < 4 or w < 4:
        return glyph_im

    # Separate bright glyph ink from dark drop shadow by luminance
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    ink_w = np.clip((luma - 0.25) / 0.55, 0.0, 1.0)[:, :, None]

    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    # Luxury hot-stamped champagne gold sheen curve (bright upper crest -> warm 18k mid -> bright lower bevel)
    wave = 0.55 * yy + 0.25 * xx + 0.14 * np.sin(yy * math.pi * 2.15 + xx * 1.4)
    t = np.clip(wave, 0.0, 1.0)[:, :, None]

    c_hi = np.array([255.0, 250.0, 232.0], dtype=np.float32)   # Specular ivory-gold crest
    c_mid = np.array([239.0, 201.0, 122.0], dtype=np.float32)  # Champagne gold body
    c_deep = np.array([196.0, 148.0, 68.0], dtype=np.float32)  # Burnished antique gold
    c_rim = np.array([252.0, 232.0, 176.0], dtype=np.float32)  # Bottom reflected rim

    foil_rgb = np.where(
        t < 0.42,
        c_hi + (c_mid - c_hi) * (t / 0.42),
        np.where(
            t < 0.78,
            c_mid + (c_deep - c_mid) * ((t - 0.42) / 0.36),
            c_deep + (c_rim - c_deep) * ((t - 0.78) / 0.22),
        ),
    )

    arr[:, :, :3] = arr[:, :, :3] * (1.0 - ink_w) + foil_rgb * ink_w
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")


def draw_four_point_star(draw: ImageDraw.ImageDraw, cx: float, cy: float, r_outer: float, r_inner: float, fill: tuple[int, int, int, int]) -> None:
    pts: list[tuple[float, float]] = []
    for i in range(8):
        ang = i * (math.pi / 4.0) - math.pi / 2.0
        r = r_outer if (i % 2 == 0) else r_inner
        pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
    draw.polygon(pts, fill=fill)


def _make_crystalline_snowflake_sprite(size_px: int, color_rgb: tuple[int, int, int], alpha_max: int = 235, blur_px: float = 0.6) -> np.ndarray:
    """Render a 2x-supersampled 6-branch dendrite snowflake sprite as premultiplied uint8 RGBA."""
    ss = 2
    s = max(16, size_px * ss)
    im = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(im)
    cx, cy = s * 0.5, s * 0.5
    rad = s * 0.38
    w_main = max(2, int(round(s * 0.045)))
    w_sub = max(1, int(round(s * 0.032)))

    for k in range(6):
        ang = k * (math.pi / 3.0)
        ex = cx + math.cos(ang) * rad
        ey = cy + math.sin(ang) * rad
        d.line([(cx, cy), (ex, ey)], fill=255, width=w_main)
        # Two pairs of delicate 60-degree crystal branches along each arm
        for frac, b_len in ((0.48, 0.32), (0.74, 0.22)):
            bx = cx + math.cos(ang) * (rad * frac)
            by = cy + math.sin(ang) * (rad * frac)
            for sign in (-1.0, 1.0):
                b_ang = ang + sign * (math.pi / 3.0)
                tx = bx + math.cos(b_ang) * (rad * b_len)
                ty = by + math.sin(b_ang) * (rad * b_len)
                d.line([(bx, by), (tx, ty)], fill=230, width=w_sub)

    d.ellipse([cx - w_main * 1.3, cy - w_main * 1.3, cx + w_main * 1.3, cy + w_main * 1.3], fill=255)
    if blur_px > 0.05:
        im = im.filter(ImageFilter.GaussianBlur(radius=blur_px * ss))
    im1 = im.resize((size_px, size_px), Image.Resampling.LANCZOS)
    a_arr = (np.array(im1, dtype=np.float32) * (alpha_max / 255.0)).clip(0, 255).astype(np.uint8)
    rgba = np.zeros((size_px, size_px, 4), dtype=np.uint8)
    rgba[:, :, 0] = color_rgb[0]
    rgba[:, :, 1] = color_rgb[1]
    rgba[:, :, 2] = color_rgb[2]
    rgba[:, :, 3] = a_arr
    return to_premult_u8(rgba)


def _make_optical_bokeh_sprite(size_px: int, color_rgb: tuple[int, int, int], alpha_max: int = 135, soft_snow: bool = False) -> np.ndarray:
    """Render an authentic cinema-lens spherical bokeh orb (or defocused near-lens snowflake) in premultiplied uint8."""
    yy = np.linspace(-1.0, 1.0, size_px, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, size_px, dtype=np.float32)[None, :]
    r = np.sqrt(xx * xx + yy * yy)

    if soft_snow:
        # Soft out-of-focus foreground snow disc passing close to a 35mm cinema lens
        profile = np.exp(-2.8 * (r ** 2)) * np.clip((1.0 - r) * 2.4, 0.0, 1.0)
    else:
        # True optical bokeh disc: luminous soft body + gentle bright edge ring + smooth outer falloff
        disc = np.clip((0.86 - r) * 6.5, 0.0, 1.0)
        ring = np.exp(-((r - 0.72) ** 2) / (2.0 * (0.09 ** 2))) * 0.48
        core = np.exp(-(r ** 2) / (2.0 * (0.52 ** 2))) * 0.62
        profile = np.clip(disc * (core + ring), 0.0, 1.0)

    a_u8 = np.clip(profile * alpha_max, 0.0, 255.0).astype(np.uint8)
    rgba = np.zeros((size_px, size_px, 4), dtype=np.uint8)
    # Brighter hot core for warm fairy lights
    core_boost = np.clip(1.0 - r * 0.85, 0.0, 1.0)
    for c_idx in range(3):
        val = color_rgb[c_idx] + (255.0 - color_rgb[c_idx]) * (core_boost * 0.35)
        rgba[:, :, c_idx] = np.clip(val, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = a_u8
    return to_premult_u8(rgba)


def build_holiday_particle_system(
    poster_w: int,
    poster_h: int,
    theme_key: str,
    snow_intensity: str = "medium",
) -> dict:
    """Pre-bake sprite atlas and deterministic multi-depth particle trajectories for back & near-lens 3D planes."""
    theme = HOLIDAY_THEMES[theme_key]
    warm1 = theme["bokeh_warm"]
    warm2 = theme["bokeh_alt"]

    sprites = {
        "bokeh_lg": _make_optical_bokeh_sprite(54, warm1, alpha_max=78, soft_snow=True),
        "bokeh_md": _make_optical_bokeh_sprite(34, warm2, alpha_max=96, soft_snow=True),
        "bokeh_sm": _make_optical_bokeh_sprite(20, (255, 255, 255), alpha_max=135, soft_snow=True),
        "crystal_md": _make_optical_bokeh_sprite(16, (255, 254, 250), alpha_max=168, soft_snow=True),
        "crystal_sm": _make_optical_bokeh_sprite(11, (248, 252, 255), alpha_max=185, soft_snow=True),
        "flurry_sm": _make_optical_bokeh_sprite(9, (255, 255, 255), alpha_max=190, soft_snow=True),
        "lens_snow_xl": _make_optical_bokeh_sprite(58, (255, 255, 252), alpha_max=108, soft_snow=True),
        "lens_snow_lg": _make_optical_bokeh_sprite(36, (255, 254, 250), alpha_max=136, soft_snow=True),
        "lens_crystal": _make_optical_bokeh_sprite(24, (255, 255, 255), alpha_max=155, soft_snow=True),
        "lens_gold": _make_optical_bokeh_sprite(20, warm1, alpha_max=130, soft_snow=True),
    }

    mult = 0.65 if snow_intensity == "low" else (1.38 if snow_intensity == "high" else 1.0)
    rng = np.random.default_rng(1225)

    back_particles: list[dict] = []
    # 1) Warm golden fairy-light bokeh orbs drifting gently upward/sideways behind the hero
    n_bokeh = max(6, int(round(11 * mult)))
    for i in range(n_bokeh):
        sp_key = ("bokeh_lg", "bokeh_md", "bokeh_sm")[i % 3]
        back_particles.append({
            "sprite": sp_key,
            "x0": float(rng.uniform(0.04, 0.96) * poster_w),
            "y0": float(rng.uniform(0.03, 0.95) * poster_h),
            "vx": float(rng.uniform(-9.0, 9.0)),
            "vy": float(rng.uniform(-14.0, 12.0)),
            "sway_amp": float(rng.uniform(8.0, 20.0)),
            "sway_freq": float(rng.uniform(0.7, 1.4)),
            "phase": float(rng.uniform(0.0, math.pi * 2.0)),
            "twinkle_freq": float(rng.uniform(1.1, 2.2)),
            "base_op": float(rng.uniform(0.62, 0.96)),
        })

    # 2) Mid-ground crystalline snowflakes & snow flurries falling behind the hero
    n_back_snow = max(10, int(round(18 * mult)))
    for i in range(n_back_snow):
        sp_key = ("crystal_md", "crystal_sm", "flurry_sm", "flurry_sm")[i % 4]
        back_particles.append({
            "sprite": sp_key,
            "x0": float(rng.uniform(0.02, 0.98) * poster_w),
            "y0": float(rng.uniform(-0.05, 1.05) * poster_h),
            "vx": float(rng.uniform(-14.0, 16.0)),
            "vy": float(rng.uniform(48.0, 96.0)),
            "sway_amp": float(rng.uniform(10.0, 24.0)),
            "sway_freq": float(rng.uniform(0.9, 1.7)),
            "phase": float(rng.uniform(0.0, math.pi * 2.0)),
            "twinkle_freq": float(rng.uniform(1.0, 2.0)),
            "base_op": float(rng.uniform(0.70, 0.98)),
        })

    # 3) Near-camera-lens foreground out-of-focus snowflakes & golden stardust (unclipped wide volume!)
    front_w = int(round(poster_w * 1.18))
    front_h = int(round(poster_h * 1.14))
    front_particles: list[dict] = []
    n_front_snow = max(8, int(round(14 * mult)))
    for i in range(n_front_snow):
        sp_key = ("lens_snow_xl", "lens_snow_lg", "lens_crystal", "lens_gold")[i % 4]
        front_particles.append({
            "sprite": sp_key,
            "x0": float(rng.uniform(0.02, 0.98) * front_w),
            "y0": float(rng.uniform(-0.05, 1.05) * front_h),
            "vx": float(rng.uniform(-22.0, 26.0)),
            "vy": float(rng.uniform(86.0, 158.0)),
            "sway_amp": float(rng.uniform(16.0, 34.0)),
            "sway_freq": float(rng.uniform(0.85, 1.55)),
            "phase": float(rng.uniform(0.0, math.pi * 2.0)),
            "twinkle_freq": float(rng.uniform(1.0, 1.9)),
            "base_op": float(rng.uniform(0.68, 0.95)),
        })

    return {
        "sprites": sprites,
        "back": back_particles,
        "front": front_particles,
        "front_size": (front_w, front_h),
    }


def build_boutique_window_ornament_plate(
    poster_w: int,
    poster_h: int,
    theme_key: str,
    pad_x: int,
    pad_top: int,
    pad_bot: int,
    has_top_tag: bool,
    fullbleed: bool = False,
) -> Image.Image:
    """Render a delicate 2x-supersampled champagne-gold luxury boutique showcase inner hairline frame
    with 4-point diamond star corner filigree (never overlapping copy blocks)."""
    theme = HOLIDAY_THEMES[theme_key]
    fr, fg, fb = theme["frame_rgb"]
    ss = 2
    W, H = poster_w * ss, poster_h * ss
    im2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im2)

    m = (30 if fullbleed else 17) * ss
    r_corner = (0 if fullbleed else 18) * ss
    line_col = (fr, fg, fb, 92)
    star_col = (fr, fg, fb, 218)
    glow_col = (fr, fg, fb, 54)

    # Delicate architectural hairline border inset inside the glass card
    if r_corner > 0:
        d.rounded_rectangle([m, m, W - 1 - m, H - 1 - m], radius=r_corner, outline=line_col, width=2)
    else:
        d.rectangle([m, m, W - 1 - m, H - 1 - m], outline=line_col, width=2)

    # Top-center diamond star crest on the upper hairline when top tags aren't crowding it
    if not has_top_tag:
        cx_top = W * 0.5
        cy_top = float(m)
        # Clear a clean gap in the top line for the centerpiece star trio
        gap_half = 54 * ss
        d.rectangle([cx_top - gap_half, cy_top - 4, cx_top + gap_half, cy_top + 4], fill=(0, 0, 0, 0))
        draw_four_point_star(d, cx_top, cy_top, 11.5 * ss, 3.2 * ss, star_col)
        draw_four_point_star(d, cx_top - 24 * ss, cy_top, 6.0 * ss, 1.8 * ss, (fr, fg, fb, 165))
        draw_four_point_star(d, cx_top + 24 * ss, cy_top, 6.0 * ss, 1.8 * ss, (fr, fg, fb, 165))

    # Subtle 4-point star pins near the 4 inner architectural corners
    c_off = m + (14 * ss)
    for sx, sy in ((c_off, c_off), (W - c_off, c_off), (c_off, H - c_off), (W - c_off, H - c_off)):
        d.ellipse([sx - 8 * ss, sy - 8 * ss, sx + 8 * ss, sy + 8 * ss], fill=glow_col)
        draw_four_point_star(d, sx, sy, 6.5 * ss, 1.9 * ss, (fr, fg, fb, 178))

    return im2.resize((poster_w, poster_h), Image.Resampling.LANCZOS)


def build_glass_sheen_strip(poster_w: int, poster_h: int, theme_key: str) -> np.ndarray:
    """Pre-bake a wide diagonal warm-champagne glass reflection texture [poster_h, poster_w * 2, 4] premultiplied uint8
    that slides smoothly across the front glass plate as the 3D camera rotates."""
    theme = HOLIDAY_THEMES[theme_key]
    fr, fg, fb = theme["frame_rgb"]
    w2 = poster_w * 2
    yy = np.linspace(0.0, 1.0, poster_h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 2.0, w2, dtype=np.float32)[None, :]

    # Diagonal light coordinate centered around u = 1.0
    u = xx + yy * 0.58
    band1 = np.exp(-((u - 1.22) ** 2) / (2.0 * (0.085 ** 2))) * 0.85
    band2 = np.exp(-((u - 1.38) ** 2) / (2.0 * (0.032 ** 2))) * 0.55
    alpha_f = np.clip((band1 + band2) * 34.0, 0.0, 44.0).astype(np.uint8)

    rgba = np.zeros((poster_h, w2, 4), dtype=np.uint8)
    rgba[:, :, 0] = min(255, int(fr * 0.4 + 255 * 0.6))
    rgba[:, :, 1] = min(255, int(fg * 0.4 + 255 * 0.6))
    rgba[:, :, 2] = min(255, int(fb * 0.35 + 255 * 0.65))
    rgba[:, :, 3] = alpha_f
    return to_premult_u8(rgba)
