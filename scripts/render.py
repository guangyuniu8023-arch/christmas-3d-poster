#!/usr/bin/env python3
"""Single-command fixed renderer for 3D Hand-Drawn Christmas Doodle Cinema Motion Posters.

Features:
- Signature 'human_tree' (人形圣诞树): conical 6-color fluffy crayon loops wrapping in 3D space
  behind & in front of the 100% pixel-locked subject, topped by a soft pale-yellow freehand star,
  lacy fluffy white snowflakes, plump airbrushed bauble dots, and thin sky-blue crayon handwriting.
- Live stroke-by-stroke hand-drawing & handwriting reveal animation (pre-baked timestamp field T(x, y)).
- 35mm wide-angle (perspective=1120px) 6-DOF dynamic cinema camera (angled pull-back reveal ->
  push-in Figure-8 Steadicam orbit -> dual-angle -24.5° & +17.5° 3D spatial showcase -> cover lock-in).
- 100% offline fonts & JS runtime, zero external network requests, Douyin in-app sandbox ready.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter
except ImportError as exc:
    print(f"DEPENDENCY_MISSING: {exc}. Install pillow and numpy.", file=sys.stderr)
    raise SystemExit(2)

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import doodle_engine as de
import holiday_fx as hfx
import layer_builder as lb

ROOT = SCRIPT_DIR.parent
TIMELINE_JS = ROOT / "assets" / "js" / "timeline-runtime.js"
ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
CINEMA_PERSPECTIVE = 1120.0

DEPTH_PRESETS = {
    "low": {
        "maxX": 18.0, "maxY": 7.5, "levY": 5.5, "levRot": 1.0,
        "dollyBg": -0.010, "dollyFg": 0.020,
        "sideRy": -18.5, "counterRy": 13.5, "explodeSpan": 160.0, "blurL1": 0.55,
        "orbitRy": 10.5, "orbitRx": 3.8, "orbitRz": 1.2,
        "openRy": 10.5, "openRx": -3.8, "openRz": -1.4, "openScale": 1.09,
    },
    "medium": {
        "maxX": 26.0, "maxY": 10.5, "levY": 8.5, "levRot": 1.5,
        "dollyBg": -0.015, "dollyFg": 0.030,
        "sideRy": -24.5, "counterRy": 17.5, "explodeSpan": 225.0, "blurL1": 0.90,
        "orbitRy": 15.0, "orbitRx": 5.2, "orbitRz": 1.8,
        "openRy": 13.5, "openRx": -4.8, "openRz": -1.8, "openScale": 1.12,
    },
    "high": {
        "maxX": 35.0, "maxY": 14.0, "levY": 12.5, "levRot": 2.2,
        "dollyBg": -0.022, "dollyFg": 0.042,
        "sideRy": -29.0, "counterRy": 21.5, "explodeSpan": 285.0, "blurL1": 1.35,
        "orbitRy": 18.5, "orbitRx": 6.6, "orbitRz": 2.3,
        "openRy": 17.0, "openRx": -6.0, "openRz": -2.3, "openScale": 1.15,
    },
}

ALLOWED_TOP_KEYS = {
    "source", "mask", "masks", "subject_point",
    "doodle_style", "look", "headline", "title", "text", "note", "subtext", "extras", "seed",
    "christmas_border",
    "canvas_mode", "orientation", "stage_theme", "holiday_theme", "snow_intensity",
    "depth_intensity", "motion_style", "camera_style",
    "explode_plates", "levitate_hero", "hero_layer",
    "duration", "fps", "trim_border", "watermark",
    "front_blocks", "back_blocks", "top_left_tag", "top_right_tag", "bottom_left", "bottom_right",
    "background",
}


class RenderError(ValueError):
    def __init__(self, code: str, message: str, remedy: str = "", details: dict | None = None):
        self.code = code
        self.message = message
        self.remedy = remedy
        self.details = details or {}
        super().__init__(f"{code}: {message}" + (f" {remedy}" if remedy else ""))


def artifact_relative_path(path: Path) -> str | None:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return None


def ease_eval(name: str, p: float) -> float:
    p = 0.0 if p <= 0.0 else (1.0 if p >= 1.0 else p)
    if name in ("none", "linear"):
        return p
    if name == "power2.out":
        u = 1.0 - p
        return 1.0 - u * u
    if name == "power3.out":
        u = 1.0 - p
        return 1.0 - u * u * u
    if name == "power3.inOut":
        return 4.0 * p * p * p if p < 0.5 else 1.0 - ((-2.0 * p + 2.0) ** 3) / 2.0
    if name == "sine.inOut":
        return -(math.cos(math.pi * p) - 1.0) / 2.0
    return p


class ScalarTimeline:
    def __init__(self, initial: dict[str, float]):
        self.initial = dict(initial)
        self.ops: list[dict] = []

    def to(self, values: dict[str, float], start: float, duration: float, ease: str = "none") -> None:
        for k, v in values.items():
            self.ops.append({
                "kind": "to",
                "key": k,
                "val": float(v),
                "start": float(start),
                "dur": max(1e-4, float(duration)),
                "ease": ease,
                "order": len(self.ops),
            })

    def evaluate(self, t: float) -> dict[str, float]:
        cur = dict(self.initial)
        ordered = sorted(self.ops, key=lambda item: (item["start"], item["order"]))
        for op in ordered:
            if t < op["start"]:
                continue
            k = op["key"]
            raw_p = min(1.0, max(0.0, (t - op["start"]) / op["dur"]))
            ep = ease_eval(op["ease"], raw_p)
            sv = cur.get(k, 0.0)
            cur[k] = sv + (op["val"] - sv) * ep
        return cur


# ---------------------------------------------------------------------------
# Config Validation
# ---------------------------------------------------------------------------

def _resolve_local_path(raw: str, base_dir: Path, field: str) -> Path:
    if not isinstance(raw, str) or not raw.strip() or "\0" in raw:
        raise RenderError("INVALID_CONFIG", f"{field} must be a non-empty file path.")
    if "://" in raw:
        raise RenderError("INVALID_CONFIG", f"{field} must be a local sandbox path, not a URL ({raw!r}).")
    p = Path(raw).expanduser()
    resolved = p.resolve() if p.is_absolute() else (base_dir / p).resolve()
    if not resolved.exists():
        raise RenderError("FILE_NOT_FOUND", f"{field} does not exist at {raw!r}.", "Upload the file to the sandbox with sandbox_upload_files first.")
    return resolved


def _extract_text_field(raw_val, default_val: str) -> str:
    if raw_val is None:
        return default_val
    if isinstance(raw_val, str):
        return raw_val.strip()
    if isinstance(raw_val, dict):
        if "text" in raw_val:
            return str(raw_val.get("text") or "").strip()
        left = str(raw_val.get("left", "")).strip()
        right = str(raw_val.get("right", ""))
        return (left + right).strip()
    raise RenderError("INVALID_CONFIG", f"Text field must be a string or object, got {type(raw_val).__name__}.")


def validate_and_normalize_config(data: dict, base_dir: Path) -> dict:
    if not isinstance(data, dict):
        raise RenderError("INVALID_CONFIG", "Configuration must be a JSON object.")
    unknown = set(data.keys()) - ALLOWED_TOP_KEYS
    if unknown:
        raise RenderError("INVALID_CONFIG", "Unknown JSON fields: " + ", ".join(sorted(unknown)))

    cfg: dict = {}
    cfg["source"] = _resolve_local_path(data.get("source", ""), base_dir, "source")

    masks_list: list[Path] = []
    if "masks" in data and data["masks"] is not None:
        if not isinstance(data["masks"], list) or not (1 <= len(data["masks"]) <= 4):
            raise RenderError("INVALID_CONFIG", "masks must be a list of 1 to 4 cutout image paths (ordered far to near).")
        for idx, item in enumerate(data["masks"]):
            masks_list.append(_resolve_local_path(item, base_dir, f"masks[{idx}]"))
    elif "mask" in data and data["mask"] is not None:
        masks_list.append(_resolve_local_path(data["mask"], base_dir, "mask"))
    cfg["masks"] = masks_list

    if "subject_point" in data and data["subject_point"] is not None:
        sp = data["subject_point"]
        if not isinstance(sp, list) or len(sp) != 2 or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not (0.0 <= float(v) <= 1.0) for v in sp):
            raise RenderError("INVALID_CONFIG", "subject_point must be [x, y] in normalized 0..1 coordinates.")
        cfg["subject_point"] = [float(sp[0]), float(sp[1])]
    else:
        cfg["subject_point"] = None

    raw_style = str(data.get("doodle_style") or data.get("look") or "human_tree").strip().lower()
    style_aliases = {
        "tree": "human_tree",
        "human-tree": "human_tree",
        "christmas_tree": "human_tree",
        "wrap": "rings",
        "notes": "starry_notes",
        "starry": "starry_notes",
        "snowfall": "snowfall_confetti",
        "confetti": "snowfall_confetti",
    }
    raw_style = style_aliases.get(raw_style, raw_style)
    if raw_style not in ("human_tree", "rings", "starry_notes", "snowfall_confetti", "auto"):
        raise RenderError("INVALID_CONFIG", "doodle_style must be 'human_tree' (default), 'rings', 'starry_notes', 'snowfall_confetti', or 'auto'.")
    cfg["doodle_style"] = raw_style

    raw_title = data.get("headline") if "headline" in data else (data.get("title") if "title" in data else data.get("text"))
    title_str = _extract_text_field(raw_title, "Merry\nChristmas")
    if len(title_str.replace("\n", "")) > 42:
        raise RenderError("COPY_TOO_LONG", "Handwritten Christmas phrase must be concise (<= 42 characters).", "Use a short warm greeting like 'Merry\\nChristmas' or '圣诞快乐'.")
    cfg["title_text"] = title_str

    raw_note = data.get("note") if "note" in data else data.get("subtext")
    note_str = _extract_text_field(raw_note, "")
    if len(note_str.replace("\n", "")) > 54:
        raise RenderError("COPY_TOO_LONG", "note text must be <= 54 characters.")
    cfg["note_text"] = note_str

    extras_raw = data.get("extras") or []
    if not isinstance(extras_raw, list):
        raise RenderError("INVALID_CONFIG", "extras must be a list (e.g. ['santa_hat']).")
    allowed_extras = {"santa_hat"}
    norm_extras = []
    for ex in extras_raw:
        s_ex = str(ex).strip().lower()
        if s_ex == "圣诞帽":
            s_ex = "santa_hat"
        if s_ex not in allowed_extras:
            raise RenderError("INVALID_CONFIG", f"Unsupported extra {ex!r}; allowed: ['santa_hat'].")
        norm_extras.append(s_ex)
    cfg["extras"] = norm_extras

    cfg["seed"] = int(data.get("seed", 1225))

    raw_border = data.get("christmas_border", "garland")
    if isinstance(raw_border, bool):
        border_style = "garland" if raw_border else "off"
    else:
        border_style = str(raw_border).strip().lower()
        if border_style in ("true", "on", "yes", "default", "christmas"):
            border_style = "garland"
        elif border_style in ("false", "none", ""):
            border_style = "off"
    if border_style not in ("garland", "off"):
        raise RenderError("INVALID_CONFIG", "christmas_border must be 'garland' (default) or 'off'.")
    cfg["christmas_border"] = border_style

    canvas_mode = str(data.get("canvas_mode", "vertical")).strip().lower()
    if canvas_mode not in ("vertical", "fullbleed", "widescreen"):
        raise RenderError("INVALID_CONFIG", "canvas_mode must be 'vertical' (default), 'fullbleed', or 'widescreen'.")
    cfg["canvas_mode"] = canvas_mode

    orientation = str(data.get("orientation", "vertical")).strip().lower()
    if orientation not in ("vertical", "landscape", "auto"):
        raise RenderError("INVALID_CONFIG", "orientation must be 'vertical', 'landscape', or 'auto'.")
    cfg["orientation"] = orientation

    raw_theme = data.get("holiday_theme") or data.get("stage_theme") or "pine-gold"
    try:
        cfg["stage_theme"] = hfx.normalize_holiday_theme(str(raw_theme))
    except ValueError as exc:
        raise RenderError("INVALID_CONFIG", str(exc)) from exc

    snow_intensity = str(data.get("snow_intensity", "low")).strip().lower()
    if snow_intensity not in ("off", "low", "medium", "high"):
        raise RenderError("INVALID_CONFIG", "snow_intensity must be 'off', 'low' (default), 'medium', or 'high'.")
    cfg["snow_intensity"] = snow_intensity

    depth_intensity = str(data.get("depth_intensity", "medium")).strip().lower()
    if depth_intensity not in DEPTH_PRESETS:
        raise RenderError("INVALID_CONFIG", "depth_intensity must be 'low', 'medium', or 'high'.")
    cfg["depth_intensity"] = depth_intensity

    raw_motion = data.get("camera_style") or data.get("motion_style") or "cinematic"
    motion_style = str(raw_motion).strip().lower()
    if motion_style == "showcase":
        motion_style = "cinematic"
    if motion_style not in ("cinematic", "subtle"):
        raise RenderError("INVALID_CONFIG", "motion_style / camera_style must be 'cinematic' (default) or 'subtle'.")
    cfg["motion_style"] = motion_style

    cfg["explode_plates"] = bool(data.get("explode_plates", motion_style != "subtle"))
    cfg["levitate_hero"] = bool(data.get("levitate_hero", False))
    cfg["trim_border"] = bool(data.get("trim_border", True))
    cfg["watermark"] = str(data.get("watermark", "")).strip()[:32]
    cfg["hero_layer_raw"] = data.get("hero_layer")

    duration = float(data.get("duration", 10.0))
    if not (4.0 <= duration <= 20.0):
        raise RenderError("INVALID_CONFIG", "duration must be between 4.0 and 20.0 seconds.")
    cfg["duration"] = duration

    fps = int(data.get("fps", 60))
    if isinstance(data.get("fps"), bool) or not (24 <= fps <= 60):
        raise RenderError("INVALID_CONFIG", "fps must be an integer between 24 and 60.")
    cfg["fps"] = fps

    bg_cfg = data.get("background")
    if bg_cfg is not None:
        if not isinstance(bg_cfg, dict):
            raise RenderError("INVALID_CONFIG", "background must be an object.")
        allowed_bg = {"mode", "image", "scene", "model", "timeout"}
        if set(bg_cfg.keys()) - allowed_bg:
            raise RenderError("INVALID_CONFIG", f"background supports only {sorted(allowed_bg)}.")
        mode = str(bg_cfg.get("mode", "seedream" if ("scene" in bg_cfg or "model" in bg_cfg) else "auto")).strip().lower()
        if mode not in ("auto", "seedream"):
            raise RenderError("INVALID_CONFIG", "background.mode must be 'auto' or 'seedream'.")
        bg_norm: dict = {"mode": mode, "scene": str(bg_cfg.get("scene", "")).strip()[:400], "timeout": int(bg_cfg.get("timeout", 180))}
        if "model" in bg_cfg and bg_cfg["model"]:
            m_val = str(bg_cfg["model"]).strip()
            if not re.fullmatch(r"(?:ep-[A-Za-z0-9_-]+|doubao-seedream-5-0-pro-[A-Za-z0-9_-]+)", m_val):
                raise RenderError("INVALID_CONFIG", "background.model must be a valid Seedream 5.0 Pro deployment ID.")
            bg_norm["model"] = m_val
        if "image" in bg_cfg and bg_cfg["image"]:
            bg_norm["image"] = _resolve_local_path(bg_cfg["image"], base_dir, "background.image")
        cfg["background"] = bg_norm
    else:
        cfg["background"] = {"mode": "auto", "scene": "", "timeout": 180}

    return cfg


# ---------------------------------------------------------------------------
# 35mm Wide-Angle 6-DOF Cinema Projection & SIMD Premultiplied Compositor
# ---------------------------------------------------------------------------

def to_premultiplied(rgba: np.ndarray) -> np.ndarray:
    return hfx.to_premult_u8(rgba)


def blit_sprite_premult(
    canvas_pre: np.ndarray,
    sprite_pre: np.ndarray,
    x: float,
    y: float,
    opacity: float = 1.0,
) -> None:
    if opacity <= 0.004:
        return
    sh, sw, _ = sprite_pre.shape
    ix, iy = int(round(x)), int(round(y))
    ch, cw, _ = canvas_pre.shape
    dx0, dy0 = max(0, ix), max(0, iy)
    dx1, dy1 = min(cw, ix + sw), min(ch, iy + sh)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sub = sprite_pre[dy0 - iy : dy0 - iy + (dy1 - dy0), dx0 - ix : dx0 - ix + (dx1 - dx0)].astype(np.uint16)
    if opacity < 0.996:
        op_i = int(round(opacity * 255.0))
        sub = (sub * op_i + 127) // 255
    dst_slice = canvas_pre[dy0:dy1, dx0:dx1]
    inv_a = 255 - sub[:, :, 3:4]
    blended = (dst_slice.astype(np.uint16) * inv_a + 127) // 255 + sub
    np.clip(blended, 0, 255, out=blended)
    dst_slice[:] = blended.astype(np.uint8)


def render_particle_plane(
    canvas_w: int,
    canvas_h: int,
    particles: list[dict],
    sprites: dict[str, np.ndarray],
    t_sec: float,
    tx: float,
    ty: float,
) -> np.ndarray:
    buf = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    wrap_margin = 76.0
    span_w = canvas_w + wrap_margin * 2.0
    span_h = canvas_h + wrap_margin * 2.0
    for p in particles:
        sp = sprites[p["sprite"]]
        sh, sw, _ = sp.shape
        px = ((p["x0"] + p["vx"] * t_sec + p["sway_amp"] * math.sin(p["sway_freq"] * t_sec + p["phase"]) + wrap_margin) % span_w) - wrap_margin + tx
        py = ((p["y0"] + p["vy"] * t_sec + wrap_margin) % span_h) - wrap_margin + ty
        twinkle = 0.78 + 0.22 * math.sin(p["twinkle_freq"] * t_sec + p["phase"])
        op = min(1.0, max(0.08, p["base_op"] * twinkle))
        blit_sprite_premult(buf, sp, px - sw * 0.5, py - sh * 0.5, opacity=op)
    return buf


def project_plate_corners(
    plate_w: int,
    plate_h: int,
    vid_w: int,
    vid_h: int,
    z_plate: float,
    rig_scale: float,
    rot_x_deg: float,
    rot_y_deg: float,
    rot_z_deg: float = 0.0,
    cam_pan_x: float = 0.0,
    cam_pan_y: float = 0.0,
    perspective: float = CINEMA_PERSPECTIVE,
) -> np.ndarray:
    hw = plate_w * 0.5
    hh = plate_h * 0.5
    local_corners = np.array([
        [-hw, -hh, z_plate],
        [ hw, -hh, z_plate],
        [ hw,  hh, z_plate],
        [-hw,  hh, z_plate],
    ], dtype=np.float64) * float(rig_scale)

    rx = math.radians(rot_x_deg)
    ry = math.radians(rot_y_deg)
    rz = math.radians(rot_z_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    out = np.zeros((4, 2), dtype=np.float32)
    for idx in range(4):
        x, y, z = local_corners[idx]
        x1 = x
        y1 = y * cx - z * sx
        z1 = y * sx + z * cx

        x2 = x1 * cy + z1 * sy
        y2 = y1
        z2 = -x1 * sy + z1 * cy

        x3 = x2 * cz - y2 * sz
        y3 = x2 * sz + y2 * cz
        z3 = z2

        denom = max(140.0, perspective - z3)
        scale_p = perspective / denom
        out[idx, 0] = float(vid_w * 0.5 + cam_pan_x + x3 * scale_p)
        out[idx, 1] = float(vid_h * 0.5 + cam_pan_y + y3 * scale_p)
    return out


def _solve_pil_perspective_coeffs(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[float, ...]:
    matrix = []
    rhs = []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        matrix.append([dx, dy, 1, 0, 0, 0, -sx * dx, -sx * dy])
        matrix.append([0, 0, 0, dx, dy, 1, -sy * dx, -sy * dy])
        rhs.append(sx)
        rhs.append(sy)
    res = np.linalg.solve(np.array(matrix, dtype=np.float64), np.array(rhs, dtype=np.float64))
    return tuple(float(v) for v in res)


def warp_and_composite_plate(
    stage_rgb_u8: np.ndarray,
    plate_premult_u8: np.ndarray,
    dst_corners: np.ndarray,
) -> None:
    vid_h, vid_w, _ = stage_rgb_u8.shape
    ph, pw, _ = plate_premult_u8.shape

    vx0 = max(0, int(math.floor(float(dst_corners[:, 0].min()) - 2)))
    vy0 = max(0, int(math.floor(float(dst_corners[:, 1].min()) - 2)))
    vx1 = min(vid_w, int(math.ceil(float(dst_corners[:, 0].max()) + 3)))
    vy1 = min(vid_h, int(math.ceil(float(dst_corners[:, 1].max()) + 3)))
    if vx1 <= vx0 or vy1 <= vy0:
        return

    rw, rh = vx1 - vx0, vy1 - vy0
    src_pts = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype=np.float32)
    shifted_dst = dst_corners - np.array([[vx0, vy0]], dtype=np.float32)

    if HAS_CV2:
        H = cv2.getPerspectiveTransform(src_pts, shifted_dst)
        warped = cv2.warpPerspective(
            plate_premult_u8, H, (rw, rh),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )
    else:
        coeffs = _solve_pil_perspective_coeffs(src_pts, shifted_dst)
        warped = np.array(
            Image.fromarray(plate_premult_u8, mode="RGBA").transform(
                (rw, rh), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )

    row_max = warped[:, :, 3].max(axis=1)
    nz = np.flatnonzero(row_max)
    if len(nz) == 0:
        return
    r0, r1 = int(nz[0]), int(nz[-1]) + 1
    w_sub = warped[r0:r1]
    roi = stage_rgb_u8[vy0 + r0 : vy0 + r1, vx0:vx1]
    a_u16 = w_sub[:, :, 3:4].astype(np.uint16)
    inv_a = 255 - a_u16
    out_u16 = (roi.astype(np.uint16) * inv_a + 127) // 255 + w_sub[:, :, :3].astype(np.uint16)
    np.clip(out_u16, 0, 255, out=out_u16)
    roi[:] = out_u16.astype(np.uint8)


def apply_card_mask_and_rim_inplace(
    plate_u8: np.ndarray,
    card_mask_u8: np.ndarray | None,
    rim_premult_u8: np.ndarray | None,
    rim_opacity: float,
    radius_px: int = 26,
) -> None:
    if card_mask_u8 is not None and radius_px > 0:
        r = radius_px + 2
        for sy, sx in ((slice(0, r), slice(0, r)), (slice(0, r), slice(-r, None)), (slice(-r, None), slice(0, r)), (slice(-r, None), slice(-r, None))):
            p_c = plate_u8[sy, sx]
            m_c = card_mask_u8[sy, sx].astype(np.uint16)
            p_c[:] = ((p_c.astype(np.uint16) * m_c + 127) // 255).astype(np.uint8)
    if rim_premult_u8 is not None and rim_opacity > 0.006:
        op_i = int(round(rim_opacity * 255.0))
        b = max(6, radius_px + 4)
        ph, pw, _ = plate_u8.shape
        for sy, sx in (
            (slice(0, b), slice(0, pw)),
            (slice(ph - b, ph), slice(0, pw)),
            (slice(b, ph - b), slice(0, 8)),
            (slice(b, ph - b), slice(pw - 8, pw)),
        ):
            r_sub = (rim_premult_u8[sy, sx].astype(np.uint16) * op_i + 127) // 255
            inv_a = 255 - r_sub[:, :, 3:4]
            dst_s = plate_u8[sy, sx]
            res = (dst_s.astype(np.uint16) * inv_a + 127) // 255 + r_sub
            np.clip(res, 0, 255, out=res)
            dst_s[:] = res.astype(np.uint8)


def transform_image_layer_into_plate(
    img_premult_u8: np.ndarray,
    card_mask_u8: np.ndarray | None,
    tx: float,
    ty: float,
    scale: float,
    rot_deg: float,
    rim_premult_u8: np.ndarray | None,
    rim_opacity: float,
    radius_px: int = 26,
) -> np.ndarray:
    ph, pw, _ = img_premult_u8.shape
    cx, cy = pw * 0.5, ph * 0.5

    if HAS_CV2:
        M = cv2.getRotationMatrix2D((cx, cy), -rot_deg, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        warped = cv2.warpAffine(
            img_premult_u8, M, (pw, ph),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )
    else:
        rad = math.radians(rot_deg)
        c_r, s_r = math.cos(rad) / scale, math.sin(rad) / scale
        a, b = c_r, s_r
        c_off = cx - a * (cx + tx) - b * (cy + ty)
        d, e = -s_r, c_r
        f_off = cy - d * (cx + tx) - e * (cy + ty)
        warped = np.array(
            Image.fromarray(img_premult_u8, mode="RGBA").transform(
                (pw, ph), Image.Transform.AFFINE, (a, b, c_off, d, e, f_off), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )

    apply_card_mask_and_rim_inplace(warped, card_mask_u8, rim_premult_u8, rim_opacity, radius_px)
    return warped


def build_stage_backdrop(vid_w: int, vid_h: int, theme_key: str) -> np.ndarray:
    theme = hfx.HOLIDAY_THEMES[theme_key]
    yy = np.linspace(0.0, 1.0, vid_h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, vid_w, dtype=np.float32)[None, :]
    dx = (xx - 0.50) * (vid_w / max(vid_w, vid_h))
    dy = (yy - 0.44) * (vid_h / max(vid_w, vid_h))
    r = np.clip(np.sqrt(dx * dx + dy * dy) * (1.35 if theme["is_light"] else 1.58), 0.0, 1.0)

    c0 = np.array(theme["c0"], dtype=np.float32)
    c1 = np.array(theme["c1"], dtype=np.float32)
    c2 = np.array(theme["c2"], dtype=np.float32)
    t1 = np.clip(r / 0.54, 0.0, 1.0)[:, :, None]
    t2 = np.clip((r - 0.54) / 0.46, 0.0, 1.0)[:, :, None]
    bg = np.where(r[:, :, None] <= 0.54, c0 + (c1 - c0) * t1, c1 + (c2 - c1) * t2)

    if not theme["is_light"]:
        # Subtle warm candlelit Christmas glow in top-left & bottom-right outer stage margins
        g1 = np.exp(-(((xx - 0.20) ** 2) / 0.09 + ((yy - 0.08) ** 2) / 0.035))
        g2 = np.exp(-(((xx - 0.82) ** 2) / 0.10 + ((yy - 0.93) ** 2) / 0.040))
        warm_pool = (g1 * 0.12 + g2 * 0.11)[:, :, None] * np.array([255.0, 206.0, 122.0], dtype=np.float32)
        bg = bg + warm_pool

    rng = np.random.default_rng(1225)
    noise = rng.normal(0.0, 0.65, size=bg.shape).astype(np.float32)
    return np.clip(bg + noise, 0.0, 255.0).astype(np.uint8)


def make_rounded_mask_and_rim(w: int, h: int, radius: int, theme_key: str) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    theme = hfx.HOLIDAY_THEMES[theme_key]
    ss = 2
    if radius > 0:
        mask2 = Image.new("L", (w * ss, h * ss), 0)
        d = ImageDraw.Draw(mask2)
        d.rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius=radius * ss, fill=255)
        mask1 = mask2.resize((w, h), Image.Resampling.LANCZOS)
        card_mask_u8: np.ndarray | None = np.array(mask1, dtype=np.uint8)[:, :, None]
    else:
        mask1 = Image.new("L", (w, h), 255)
        card_mask_u8 = None

    rim2 = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(rim2)
    outer_col = theme["rim_outer"]
    inner_col = theme["rim_inner"]
    if radius > 0:
        dr.rounded_rectangle([1, 1, w * ss - 2, h * ss - 2], radius=max(1, radius * ss), outline=outer_col, width=3)
        dr.rounded_rectangle([4, 4, w * ss - 5, h * ss - 5], radius=max(1, radius * ss - 3), outline=inner_col, width=2)
    else:
        dr.rectangle([2, 2, w * ss - 3, h * ss - 3], outline=outer_col, width=4)
    rim1 = rim2.resize((w, h), Image.Resampling.LANCZOS)
    rim_premult = to_premultiplied(np.array(rim1, dtype=np.uint8))

    spad = 76
    sh_mask = Image.new("L", (w + spad * 2, h + spad * 2), 0)
    sh_mask.paste(mask1, (spad, spad + 20))
    sh_mask = sh_mask.filter(ImageFilter.GaussianBlur(radius=36))
    sh_factor = 0.34 if theme["is_light"] else 0.76
    sh_rgba = np.zeros((h + spad * 2, w + spad * 2, 4), dtype=np.uint8)
    sh_rgba[:, :, 3] = (np.array(sh_mask, dtype=np.float32) * sh_factor).clip(0, 255).astype(np.uint8)
    return card_mask_u8, rim_premult, to_premultiplied(sh_rgba)


# ---------------------------------------------------------------------------
# Offline HyperFrames HTML Bundle (Zero External URLs)
# ---------------------------------------------------------------------------

def _unpremult_to_pil(pre_u8: np.ndarray) -> Image.Image:
    rgba = np.zeros_like(pre_u8)
    a = pre_u8[:, :, 3:4].astype(np.float32)
    nz = a > 0
    rgb = np.divide(pre_u8[:, :, :3].astype(np.float32) * 255.0, np.maximum(1.0, a), where=np.broadcast_to(nz, pre_u8[:, :, :3].shape), out=np.zeros_like(pre_u8[:, :, :3], dtype=np.float32))
    rgba[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    rgba[:, :, 3:4] = pre_u8[:, :, 3:4]
    return Image.fromarray(rgba, mode="RGBA")


def write_offline_hyperframes_bundle(
    bundle_dir: Path,
    cfg: dict,
    bg_rgb: np.ndarray,
    fg_rgbas: list[np.ndarray],
    back_doodle_pre: np.ndarray,
    front_doodle_pre: np.ndarray,
    border_doodle_pre: np.ndarray | None,
    vid_w: int,
    vid_h: int,
    poster_w: int,
    poster_h: int,
    plate_specs: list[dict],
    depth: dict,
) -> dict:
    assets_dir = bundle_dir / "assets"
    js_out = assets_dir / "js"
    js_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TIMELINE_JS, js_out / "timeline-runtime.js")

    Image.fromarray(bg_rgb, mode="RGB").save(assets_dir / "L1.jpg", quality=94)
    for idx, fg in enumerate(fg_rgbas, start=2):
        Image.fromarray(fg, mode="RGBA").save(assets_dir / f"L{idx}.png", optimize=True)
    _unpremult_to_pil(back_doodle_pre).save(assets_dir / "doodle_back.png", optimize=True)
    _unpremult_to_pil(front_doodle_pre).save(assets_dir / "doodle_front.png", optimize=True)
    if border_doodle_pre is not None:
        _unpremult_to_pil(border_doodle_pre).save(assets_dir / "doodle_border.png", optimize=True)

    radius_px = 0 if cfg["canvas_mode"] == "fullbleed" else 26
    theme = hfx.HOLIDAY_THEMES[cfg["stage_theme"]]
    dur = cfg["duration"]
    s_f = dur / 10.0

    plates_html: list[str] = []
    for p in plate_specs:
        if p["kind"] == "image":
            cls = "plate plate-bg" if p["is_bg"] else "plate plate-fg"
            plates_html.append(
                f'<div class="{cls}" id="{p["id"]}">'
                f'<img class="layer-img" id="{p["imgId"]}" src="{p["asset"]}" alt="{p["id"]}" />'
                f'<div class="plate-rim" id="{p["rimId"]}"></div>'
                f"</div>"
            )
        elif p["kind"] == "doodle_back":
            plates_html.append(
                f'<div class="plate plate-fg" id="plateDoodleBack">'
                f'<img class="layer-img" id="imgDoodleBack" src="assets/doodle_back.png" alt="doodleBack" />'
                f'<div class="plate-rim" id="rimDoodleBack"></div>'
                f"</div>"
            )
        elif p["kind"] == "doodle_front":
            plates_html.append(
                f'<div class="plate plate-fg" id="plateDoodleFront">'
                f'<img class="layer-img" id="imgDoodleFront" src="assets/doodle_front.png" alt="doodleFront" />'
                f'<div class="plate-rim" id="rimDoodleFront"></div>'
                f"</div>"
            )
        elif p["kind"] == "doodle_border":
            plates_html.append(
                f'<div class="plate plate-fg" id="plateBorder">'
                f'<img class="layer-img" id="imgBorder" src="assets/doodle_border.png" alt="doodleBorder" />'
                f'<div class="plate-rim" id="rimBorder"></div>'
                f"</div>"
            )

    html_out = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>Christmas 3D Doodle Motion Poster</title>
  <script src="assets/js/timeline-runtime.js"></script>
  <style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    html, body {{ width: {vid_w}px; height: {vid_h}px; overflow: hidden; background: #05080d; }}
    #root {{
      position: relative; width: {vid_w}px; height: {vid_h}px; overflow: hidden;
      background: {theme["css_bg"]};
      display: flex; align-items: center; justify-content: center;
    }}
    .poster-rig {{ position: relative; width: {poster_w}px; height: {poster_h}px; transform-style: preserve-3d; }}
    .plate {{ position: absolute; inset: 0; border-radius: {radius_px}px; overflow: hidden; backface-visibility: hidden; }}
    .plate-bg {{ box-shadow: 0 38px 96px rgba(0,0,0,0.78); }}
    .plate-fg {{ background: transparent; pointer-events: none; }}
    .layer-img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }}
    .plate-rim {{ position: absolute; inset: 0; border-radius: {radius_px}px; border: 2px solid rgba(255,255,255,0); pointer-events: none; }}
  </style>
</head>
<body>
  <div id="root" data-composition-id="christmas-doodle-3d" data-width="{vid_w}" data-height="{vid_h}" data-start="0" data-duration="{dur}">
    <div class="poster-rig" id="posterRig">{"".join(plates_html)}</div>
  </div>
  <script>
    const DEPTH = {json.dumps(depth)};
    const PLATES = {json.dumps([p for p in plate_specs if p["kind"] in ("image", "doodle_back", "doodle_front", "doodle_border")])};
    const rig = document.getElementById('posterRig');
    const plateEls = PLATES.map((p, idx) => ({{
      spec: p, idx,
      el: document.getElementById(p.id),
      img: document.getElementById(p.imgId || (p.kind === 'doodle_back' ? 'imgDoodleBack' : (p.kind === 'doodle_border' ? 'imgBorder' : 'imgDoodleFront'))),
      rim: p.rimId ? document.getElementById(p.rimId) : null,
    }}));
    const st = {{
      camX: 0.55, camY: -0.20, rotY: DEPTH.openRy, rotX: DEPTH.openRx, rotZ: DEPTH.openRz,
      rigScale: DEPTH.openScale, panX: 20, panY: 24, dolly: 0, explode: 0.34
    }};
    function renderFrame() {{
      rig.style.transform = `translate3d(${{st.panX.toFixed(2)}}px, ${{st.panY.toFixed(2)}}px, 0) perspective({int(CINEMA_PERSPECTIVE)}px) scale(${{st.rigScale.toFixed(4)}}) rotateZ(${{st.rotZ.toFixed(3)}}deg) rotateY(${{st.rotY.toFixed(3)}}deg) rotateX(${{st.rotX.toFixed(3)}}deg)`;
      for (const item of plateEls) {{
        const p = item.spec;
        const baseZ = (item.idx - plateEls.length * 0.5) * 2.5;
        const z = baseZ + p.norm * (DEPTH.explodeSpan * 0.5) * st.explode;
        item.el.style.transform = `translateZ(${{z.toFixed(2)}}px)`;
        if (item.rim) item.rim.style.borderColor = `rgba(255, 246, 224, ${{(p.is_bg ? Math.max(0.24, 0.56 * st.explode) : 0.54 * st.explode).toFixed(3)}})`;
        if (item.img) {{
          if (p.kind === 'doodle_border') {{
            item.img.style.transform = 'translate3d(0px, 0px, 0) scale(1)';
          }} else {{
            const tx = st.camX * DEPTH.maxX * p.norm;
            const ty = st.camY * DEPTH.maxY * p.norm;
            const sc = 1.10 + (p.is_bg ? DEPTH.dollyBg * st.dolly : DEPTH.dollyFg * ((p.norm + 1) * 0.5) * st.dolly);
            item.img.style.transform = `translate3d(${{tx.toFixed(2)}}px, ${{ty.toFixed(2)}}px, 0) scale(${{sc.toFixed(4)}})`;
          }}
        }}
      }}
    }}
    const tl = PosterTimeline.timeline({{ paused: true, onUpdate: renderFrame }});
    tl.to(st, {{ rigScale: 1.00, rotY: -2.5, rotX: 1.2, rotZ: 0.3, panX: -4, panY: -2, explode: 0.12, camX: -0.14, camY: 0.06, dolly: 0.25, duration: {round(2.55*s_f,3)}, ease: 'power3.out' }}, 0);
    tl.to(st, {{ rigScale: 1.065, rotY: DEPTH.orbitRy, rotX: -DEPTH.orbitRx, rotZ: DEPTH.orbitRz, panX: 18, panY: -12, explode: 0.26, camX: 0.96, camY: 0.32, dolly: 0.82, duration: {round(1.40*s_f,3)}, ease: 'sine.inOut' }}, {round(2.55*s_f,3)});
    tl.to(st, {{ rigScale: 0.965, rotY: -DEPTH.orbitRy*1.05, rotX: DEPTH.orbitRx*1.05, rotZ: -DEPTH.orbitRz, panX: -18, panY: 10, explode: 0.30, camX: -0.98, camY: -0.30, dolly: 1.0, duration: {round(1.45*s_f,3)}, ease: 'sine.inOut' }}, {round(3.95*s_f,3)});
    tl.to(st, {{ rigScale: 0.88, rotY: DEPTH.sideRy, rotX: 8.8, rotZ: -2.2, panX: 16, panY: -8, explode: 1.0, camX: -0.28, camY: 0.12, dolly: 0.66, duration: {round(1.35*s_f,3)}, ease: 'power3.inOut' }}, {round(5.40*s_f,3)});
    tl.to(st, {{ rigScale: 0.93, rotY: DEPTH.counterRy, rotX: -5.2, rotZ: 1.7, panX: -14, panY: 8, explode: 0.78, camX: 0.34, camY: -0.10, dolly: 0.56, duration: {round(1.55*s_f,3)}, ease: 'power3.inOut' }}, {round(6.75*s_f,3)});
    tl.to(st, {{ rigScale: 1.0, rotY: 0, rotX: 0, rotZ: 0, panX: 0, panY: 0, explode: 0, camX: 0, camY: 0, dolly: 0.40, duration: {round(1.60*s_f,3)}, ease: 'power3.out' }}, {round(8.30*s_f,3)});
    window.__timelines = window.__timelines || {{}};
    window.__timelines['christmas-doodle-3d'] = tl;
    window.addEventListener('hf-seek', function (e) {{
      if (e && e.detail && typeof e.detail.time === 'number') tl.seek(e.detail.time);
    }});
    tl.seek(0);
  </script>
</body>
</html>
"""
    if "http://" in html_out or "https://" in html_out:
        raise RenderError("EXTERNAL_URL_FORBIDDEN", "Generated bundle unexpectedly contained an external HTTP/HTTPS URL.")

    (bundle_dir / "index.html").write_text(html_out, encoding="utf-8")
    (bundle_dir / "hyperframes.json").write_text(
        json.dumps(
            {
                "name": "christmas-doodle-3d",
                "version": "2.0.0",
                "entry": "index.html",
                "width": vid_w,
                "height": vid_h,
                "fps": cfg["fps"],
                "duration": dur,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"entry_html": str(bundle_dir / "index.html")}


# ---------------------------------------------------------------------------
# QA Contact Sheets & Optional Seedream Helper
# ---------------------------------------------------------------------------

def save_layers_qa_sheet(qa_path: Path, orig_card_rgb: np.ndarray, bg_rgb: np.ndarray, fg_rgbas: list[np.ndarray]) -> list[dict]:
    ph, pw, _ = bg_rgb.shape
    tw = 300
    th = max(120, int(round(tw * ph / pw)))

    cb = np.zeros((th, tw, 3), dtype=np.uint8)
    for y in range(0, th, 16):
        for x in range(0, tw, 16):
            cb[y : y + 16, x : x + 16] = 38 if ((x // 16 + y // 16) % 2 == 0) else 56
    cb_pil = Image.fromarray(cb, "RGB").convert("RGBA")

    panels: list[tuple[str, Image.Image]] = [
        ("Framed Source", Image.fromarray(orig_card_rgb, "RGB").resize((tw, th), Image.Resampling.LANCZOS)),
        ("L1 Clean BG", Image.fromarray(bg_rgb, "RGB").resize((tw, th), Image.Resampling.LANCZOS)),
    ]
    recomp = Image.fromarray(bg_rgb, "RGB").convert("RGBA").resize((tw, th), Image.Resampling.LANCZOS)
    layer_stats: list[dict] = [
        {"layer": "L1", "size": [pw, ph], "mode": "RGB", "alpha_zero_pct": 0.0, "alpha_ok": True}
    ]
    for idx, fg in enumerate(fg_rgbas, start=2):
        zero_pct = round(float((fg[:, :, 3] == 0).mean() * 100.0), 1)
        fg_small = Image.fromarray(fg, "RGBA").resize((tw, th), Image.Resampling.LANCZOS)
        recomp = Image.alpha_composite(recomp, fg_small)
        panels.append((f"L{idx} RGBA ({zero_pct}% empty)", Image.alpha_composite(cb_pil, fg_small).convert("RGB")))
        layer_stats.append({
            "layer": f"L{idx}",
            "size": [pw, ph],
            "mode": "RGBA",
            "alpha_zero_pct": zero_pct,
            "alpha_ok": bool(5.0 < zero_pct < 99.5),
        })

    panels.append(("Re-Composited", recomp.convert("RGB")))
    sheet = Image.new("RGB", (tw * len(panels), th + 40), (11, 15, 22))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, img) in enumerate(panels):
        sheet.paste(img, (idx * tw, 40))
        draw.text((idx * tw + 10, 12), label, fill=(238, 244, 255))
    sheet.save(qa_path)
    return layer_stats


def save_keyframes_qa_sheet(qa_path: Path, captured_frames: list[tuple[float, np.ndarray]]) -> None:
    if not captured_frames:
        return
    fh, fw, _ = captured_frames[0][1].shape
    tw = 340 if fh >= fw else 560
    th = int(round(tw * fh / fw))
    cols = 3
    rows = (len(captured_frames) + cols - 1) // cols
    sheet = Image.new("RGB", (tw * cols, th * rows), (8, 10, 16))
    for idx, (ts, rgb) in enumerate(captured_frames):
        thumb = Image.fromarray(rgb, "RGB").resize((tw, th), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(thumb)
        d.rectangle([10, 10, 128, 38], fill=(8, 12, 18))
        d.text((20, 17), f"t = {ts:.2f}s", fill=(244, 248, 255))
        sheet.paste(thumb, ((idx % cols) * tw, (idx // cols) * th))
    sheet.save(qa_path)


def maybe_handle_seedream_background(
    cfg: dict,
    work_dir: Path,
    src_rgb_arr: np.ndarray,
    union_alpha: np.ndarray,
) -> tuple[np.ndarray | None, dict | None]:
    bg_cfg = cfg["background"]
    if bg_cfg.get("image"):
        locked = lb.apply_external_background(src_rgb_arr, union_alpha, bg_cfg["image"])
        return locked, {"provider": "seedream-external-image", "original_bg_locked": True}

    if bg_cfg.get("mode") != "seedream":
        return None, None

    h, w, _ = src_rgb_arr.shape
    dilate_px = max(9, int(round(min(h, w) * 0.018)))
    mask_pil = Image.fromarray(((union_alpha > 18).astype(np.uint8)) * 255, mode="L").filter(ImageFilter.MaxFilter(size=dilate_px | 1))
    hole = np.array(mask_pil, dtype=np.uint8) > 32

    marker = np.array([255, 0, 255], dtype=np.uint8)
    req_arr = src_rgb_arr.copy()
    req_arr[hole] = marker
    req_path = work_dir / "background-request.png"
    Image.fromarray(req_arr, "RGB").save(req_path)

    scene_note = f" Scene context: {bg_cfg['scene']}" if bg_cfg.get("scene") else ""
    prompt = (
        "Remove the solid #FF00FF magenta cutout region and reconstruct only the missing natural background surface, "
        "continuing the exact surrounding lighting, perspective, depth of field, and material texture. "
        "Keep all non-magenta pixels completely unchanged. Do not add any person, product, text, logo, or extra object."
        + scene_note
    )

    api_key = os.environ.get("ARK_API_KEY") or os.environ.get("SEEDREAM_API_KEY")
    model_id = bg_cfg.get("model") or os.environ.get("BANANA3_SEEDREAM_MODEL") or os.environ.get("REDTHREAD_SEEDREAM_MODEL") or os.environ.get("ARK_IMAGE_MODEL")

    if api_key and model_id:
        b64_req = base64.b64encode(req_path.read_bytes()).decode("ascii")
        payload = {
            "model": model_id,
            "prompt": prompt,
            "image": f"data:image/png;base64,{b64_req}",
            "response_format": "b64_json",
        }
        req = Request(
            f"{ARK_BASE_URL}/images/generations",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=bg_cfg.get("timeout", 180)) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            b64_out = body["data"][0]["b64_json"]
            gen_path = work_dir / "background-generated.png"
            gen_path.write_bytes(base64.b64decode(b64_out))
            locked = lb.apply_external_background(src_rgb_arr, union_alpha, gen_path)
            return locked, {"provider": "seedream-ark-api", "original_bg_locked": True}
        except (HTTPError, URLError, KeyError, ValueError) as exc:
            raise RenderError("BACKGROUND_API_FAILED", f"Seedream background request failed: {exc}", "Stop or use default automatic background synthesis.") from exc

    needs_resp = {
        "status": "needs_background",
        "background": {
            "requested_model": "Seedream 5.0 Pro",
            "request_image": str(req_path),
            "reference_image": {
                "path": str(req_path),
                "relative_path": artifact_relative_path(req_path),
            },
            "prompt": prompt,
            "target_size": [w, h],
        },
    }
    return None, needs_resp


def locate_ffmpeg() -> str | None:
    for candidate in (
        shutil.which("ffmpeg"),
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
        "/opt/aiservice/render/node_modules/ffmpeg-static/ffmpeg",
    ):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    opt_root = Path("/opt/aiservice/render/node_modules")
    if opt_root.is_dir():
        for p in opt_root.glob("**/ffmpeg"):
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def auto_segment_macos_if_needed(source_rgb_path: Path, work_dir: Path, subject_point: list[float] | None) -> Path:
    if sys.platform != "darwin":
        raise RenderError(
            "MASK_REQUIRED",
            "mask (or masks) is required.",
            "Run host tool subject_cutout on the target subject, upload the cutout via sandbox_upload_files, and pass its sandbox path in 'mask'.",
        )
    swift_script = SCRIPT_DIR / "segment_macos.swift"
    out_mask = work_dir / "auto_vision_mask.png"
    cmd = ["swift", str(swift_script), str(source_rgb_path), str(out_mask)]
    if subject_point is not None:
        cmd.extend([str(subject_point[0]), str(subject_point[1])])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_mask.exists():
        raise RenderError("SEGMENTATION_FAILED", proc.stderr.strip() or "Apple Vision segmentation failed.", "Provide an explicit mask path.")
    return out_mask


# ---------------------------------------------------------------------------
# Main End-to-End 3D Hand-Drawn Christmas Doodle Cinema Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(cfg: dict, out_dir: Path) -> tuple[dict, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    outputs_dir = out_dir / "outputs"
    bundle_dir = out_dir / "bundle"
    work_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify 100% offline glyph coverage across bundled handwriting + CJK fonts
    missing_chars = de.verify_doodle_glyphs([cfg["title_text"], cfg["note_text"], cfg["watermark"]])
    if missing_chars:
        raise RenderError("MISSING_GLYPHS", f"Bundled handwriting fonts do not cover characters: {''.join(missing_chars)!r}.", "Replace unsupported rare symbols or emojis.")

    # 2. Load EXIF-corrected source image & parse cutout mask(s)
    src_im = lb.load_exif_rgb(cfg["source"])
    orig_w, orig_h = src_im.size
    src_arr = np.array(src_im, dtype=np.uint8)

    mask_paths = list(cfg["masks"])
    segmentation_source = "external-mask"
    if not mask_paths:
        norm_src_png = work_dir / "source_exif.png"
        src_im.save(norm_src_png)
        mask_paths = [auto_segment_macos_if_needed(norm_src_png, work_dir, cfg["subject_point"])]
        segmentation_source = "macos-vision-fallback"

    raw_alphas = [lb.parse_cutout_alpha(mp, (orig_w, orig_h)) for mp in mask_paths]

    border_trimmed = False
    if cfg["trim_border"]:
        crop_box = lb.detect_solid_border_crop(src_arr, raw_alphas)
        if crop_box is not None:
            cx0, cy0, cx1, cy1 = crop_box
            src_arr = src_arr[cy0:cy1, cx0:cx1]
            raw_alphas = [a[cy0:cy1, cx0:cx1] for a in raw_alphas]
            border_trimmed = True

    disjoint_alphas: list[np.ndarray] = []
    nearer_union = np.zeros_like(raw_alphas[0], dtype=np.float32)
    for alpha in reversed(raw_alphas):
        af = alpha.astype(np.float32)
        occluded_af = np.clip(af * (1.0 - nearer_union / 255.0), 0.0, 255.0).astype(np.uint8)
        disjoint_alphas.append(occluded_af)
        nearer_union = np.maximum(nearer_union, af)
    disjoint_alphas.reverse()

    union_alpha = np.zeros_like(disjoint_alphas[0], dtype=np.uint8)
    for a in disjoint_alphas:
        union_alpha = np.maximum(union_alpha, a)

    # 3. Synthesize clean L1 background
    seedream_bg, seedream_info = maybe_handle_seedream_background(cfg, work_dir, src_arr, union_alpha)
    if seedream_info and seedream_info.get("status") == "needs_background":
        return seedream_info, 2

    if seedream_bg is not None:
        clean_bg_full = seedream_bg
        bg_complexity = 0.0
        bg_meta = seedream_info or {"provider": "seedream", "original_bg_locked": True}
    else:
        clean_bg_full, bg_complexity = lb.synthesize_clean_background(src_arr, union_alpha)
        bg_meta = {"provider": "builtin-multiscale-inpaint", "original_bg_locked": True, "bg_complexity": bg_complexity}

    fg_rgbas_full = [lb.defringe_foreground_rgba(src_arr, a) for a in disjoint_alphas]

    # 4. Resolve vertical / fullbleed / widescreen dimensions & subject-aware framing
    cur_h, cur_w, _ = src_arr.shape
    canvas_mode = cfg["canvas_mode"]
    if canvas_mode == "vertical":
        vid_w, vid_h = 1080, 1920
        poster_w = 920
        raw_card_h = int(round(poster_w * cur_h / max(1, cur_w)))
        poster_h = max(1240, min(1520, raw_card_h)) // 2 * 2
    elif canvas_mode == "fullbleed":
        if cfg["orientation"] == "landscape" or (cfg["orientation"] == "auto" and cur_w > cur_h * 1.15):
            vid_w, vid_h = 1920, 1080
        else:
            vid_w, vid_h = 1080, 1920
        poster_w, poster_h = vid_w, vid_h
    else:
        vid_w, vid_h = 1920, 1080
        poster_h = 920
        raw_card_w = int(round(poster_h * cur_w / max(1, cur_h)))
        poster_w = max(660, min(880, raw_card_w)) // 2 * 2

    bg_card, fg_cards, frame_meta = lb.frame_layers_to_target(clean_bg_full, fg_rgbas_full, poster_w, poster_h)
    orig_framed_bg, _, _ = lb.frame_layers_to_target(src_arr, fg_rgbas_full, poster_w, poster_h)

    qa_layers_path = work_dir / "qa_layers.png"
    layer_stats = save_layers_qa_sheet(qa_layers_path, orig_framed_bg, bg_card, fg_cards)

    # 5. Build Pre-Baked Freehand Doodle & Handwriting Stroke-Time Planes (Back + Front wrapping Hero in 3D!)
    dur = cfg["duration"]
    s_f = dur / 10.0
    back_doodle_cv, front_doodle_cv, resolved_style = de.build_christmas_doodle_planes(
        bg_card_rgb=bg_card,
        hero_fg_rgba=fg_cards[-1],
        doodle_style=cfg["doodle_style"],
        title_text=cfg["title_text"],
        note_text=cfg["note_text"],
        extras=cfg["extras"],
        seed=cfg["seed"],
        time_scale=s_f,
    )
    border_on = (cfg["christmas_border"] != "off")
    border_doodle_cv = de.build_christmas_border_canvas(
        poster_w=poster_w,
        poster_h=poster_h,
        bg_card_rgb=bg_card,
        border_style=cfg["christmas_border"],
        seed=cfg["seed"],
        time_scale=s_f,
    ) if border_on else None

    # 6. Build Ordered Z-Stack (L1 -> Back Snow -> Back Doodle Arcs -> Hero L2..LN -> Front Doodle Arcs & Script -> 1.0x Christmas Border -> Near-Lens Snow)
    n_layers = 1 + len(fg_cards)
    hero_idx = int(cfg["hero_layer_raw"]) if cfg["hero_layer_raw"] is not None else n_layers
    hero_idx = max(2, min(n_layers, hero_idx))
    cfg["hero_idx"] = hero_idx

    photo_z_scale = 0.56 if (seedream_bg is None and bg_complexity >= 0.26) else 1.0
    snow_on = (cfg["snow_intensity"] != "off")

    plate_specs: list[dict] = []
    for idx in range(1, n_layers + 1):
        raw_norm = -1.0 + 2.0 * (idx - 1) / max(1, n_layers - 1)
        norm = round(raw_norm * photo_z_scale, 4)
        plate_specs.append({
            "kind": "image",
            "layer_idx": idx,
            "id": f"plateL{idx}",
            "imgId": f"layerL{idx}",
            "rimId": f"rimL{idx}",
            "asset": "assets/L1.jpg" if idx == 1 else f"assets/L{idx}.png",
            "is_bg": (idx == 1),
            "is_hero": (idx == hero_idx),
            "norm": norm,
        })
        if idx == 1 and snow_on:
            plate_specs.append({
                "kind": "snow_back",
                "id": "plateSnowBack",
                "rimId": "",
                "norm": round((-0.52) * photo_z_scale, 4),
            })
        if idx == hero_idx - 1:
            plate_specs.append({
                "kind": "doodle_back",
                "id": "plateDoodleBack",
                "rimId": "rimDoodleBack",
                "norm": round((-0.12) * photo_z_scale, 4),
            })

    plate_specs.append({
        "kind": "doodle_front",
        "id": "plateDoodleFront",
        "rimId": "rimDoodleFront",
        "norm": 1.38,
    })
    if border_on:
        plate_specs.append({
            "kind": "doodle_border",
            "id": "plateBorder",
            "rimId": "rimBorder",
            "norm": 1.62,
        })
    if snow_on:
        plate_specs.append({
            "kind": "snow_front",
            "id": "plateSnowFront",
            "rimId": "",
            "norm": 1.98,
        })

    depth = dict(DEPTH_PRESETS[cfg["depth_intensity"]])

    # 7. Write Offline HyperFrames HTML Bundle (Zero External Network Calls)
    bundle_meta = write_offline_hyperframes_bundle(
        bundle_dir=bundle_dir,
        cfg=cfg,
        bg_rgb=bg_card,
        fg_rgbas=fg_cards,
        back_doodle_pre=back_doodle_cv.finalize_premult(),
        front_doodle_pre=front_doodle_cv.finalize_premult(),
        border_doodle_pre=(border_doodle_cv.finalize_premult() if border_doodle_cv is not None else None),
        vid_w=vid_w,
        vid_h=vid_h,
        poster_w=poster_w,
        poster_h=poster_h,
        plate_specs=plate_specs,
        depth=depth,
    )

    # 8. Build 4-Act Dynamic 35mm Cinema Camera Timeline
    is_cinematic = (cfg["motion_style"] == "cinematic")
    init_state: dict[str, float] = {
        "camX": 0.55 if is_cinematic else 0.22,
        "camY": -0.20 if is_cinematic else -0.08,
        "rotY": depth["openRy"] if is_cinematic else 5.0,
        "rotX": depth["openRx"] if is_cinematic else -2.0,
        "rotZ": depth["openRz"] if is_cinematic else -0.6,
        "rigScale": depth["openScale"] if is_cinematic else 1.04,
        "panX": 20.0 if is_cinematic else 6.0,
        "panY": 24.0 if is_cinematic else 8.0,
        "dolly": 0.0,
        "explode": (0.34 if cfg["explode_plates"] else 0.14) if is_cinematic else 0.0,
        "levPhase": 0.0,
        "blurL1": 0.0,
    }
    tl = ScalarTimeline(init_state)
    tl.to({"levPhase": math.pi * 4.0}, 0.0, dur, "none")

    # Act 1 (0.0 -> 2.55s): Angled 3D Close-Up Pull-Back while Human Christmas Tree & Handwriting Draw Stroke-by-Stroke!
    tl.to(
        {
            "rigScale": 1.00, "rotY": -2.5, "rotX": 1.2, "rotZ": 0.3,
            "panX": -4.0, "panY": -2.0,
            "explode": 0.12 if cfg["explode_plates"] else 0.0,
            "camX": -0.14, "camY": 0.06, "dolly": 0.25,
        },
        0.0, 2.55 * s_f, "power3.out",
    )

    # Act 2 (2.55 -> 5.40s): Dynamic Push-In + Figure-8 3-Axis Cinema Orbit
    orb_mult = 1.0 if is_cinematic else 0.50
    tl.to(
        {
            "rigScale": 1.065 if is_cinematic else 1.02,
            "rotY": depth["orbitRy"] * orb_mult,
            "rotX": -depth["orbitRx"] * orb_mult,
            "rotZ": depth["orbitRz"] * orb_mult,
            "panX": 18.0 * orb_mult, "panY": -12.0 * orb_mult,
            "explode": 0.26 if (is_cinematic and cfg["explode_plates"]) else 0.0,
            "camX": 0.96 * orb_mult, "camY": 0.32 * orb_mult,
            "dolly": 0.82, "blurL1": depth["blurL1"],
        },
        2.55 * s_f, 1.40 * s_f, "sine.inOut",
    )
    tl.to(
        {
            "rigScale": 0.965 if is_cinematic else 0.99,
            "rotY": -depth["orbitRy"] * 1.05 * orb_mult,
            "rotX": depth["orbitRx"] * 1.05 * orb_mult,
            "rotZ": -depth["orbitRz"] * orb_mult,
            "panX": -18.0 * orb_mult, "panY": 10.0 * orb_mult,
            "explode": 0.30 if (is_cinematic and cfg["explode_plates"]) else 0.0,
            "camX": -0.98 * orb_mult, "camY": -0.30 * orb_mult,
            "dolly": 1.00,
        },
        3.95 * s_f, 1.45 * s_f, "sine.inOut",
    )

    # Act 3 (5.40 -> 8.30s): Dual-Angle 3D Spatial Showcase (-24.5° Left -> +17.5° Right) + Act 4 Finale Lock
    if cfg["explode_plates"]:
        tl.to(
            {
                "rigScale": 0.88,
                "rotY": depth["sideRy"],
                "rotX": 8.8,
                "rotZ": -2.2,
                "panX": 16.0, "panY": -8.0,
                "explode": 1.00,
                "camX": -0.28, "camY": 0.12,
                "dolly": 0.66,
            },
            5.40 * s_f, 1.35 * s_f, "power3.inOut",
        )
        tl.to(
            {
                "rigScale": 0.93,
                "rotY": depth["counterRy"],
                "rotX": -5.2,
                "rotZ": 1.7,
                "panX": -14.0, "panY": 8.0,
                "explode": 0.78,
                "camX": 0.34, "camY": -0.10,
                "dolly": 0.56,
            },
            6.75 * s_f, 1.55 * s_f, "power3.inOut",
        )
        tl.to(
            {
                "rigScale": 1.00, "rotY": 0.0, "rotX": 0.0, "rotZ": 0.0,
                "panX": 0.0, "panY": 0.0, "explode": 0.0,
                "camX": 0.0, "camY": 0.0, "dolly": 0.40, "blurL1": 0.30,
            },
            8.30 * s_f, 1.60 * s_f, "power3.out",
        )
    else:
        tl.to(
            {
                "rigScale": 1.02, "rotY": depth["orbitRy"] * 0.45, "rotX": -depth["orbitRx"] * 0.4, "rotZ": 0.6,
                "panX": 8.0, "panY": -4.0, "camX": 0.45, "camY": 0.16, "dolly": 0.72,
            },
            5.40 * s_f, 2.00 * s_f, "sine.inOut",
        )
        tl.to(
            {
                "rigScale": 1.00, "rotY": 0.0, "rotX": 0.0, "rotZ": 0.0,
                "panX": 0.0, "panY": 0.0, "camX": 0.0, "camY": 0.0, "dolly": 0.40, "blurL1": 0.25,
            },
            7.40 * s_f, 2.50 * s_f, "sine.inOut",
        )

    # 9. Precompute Premultiplied uint8 Textures
    theme_key = cfg["stage_theme"]
    stage_base_u8 = build_stage_backdrop(vid_w, vid_h, theme_key)
    radius_px = 0 if canvas_mode == "fullbleed" else 26
    card_mask_u8, rim_premult, card_shadow_premult = make_rounded_mask_and_rim(poster_w, poster_h, radius_px, theme_key)

    bg_rgba_sharp = np.dstack([bg_card, np.full((poster_h, poster_w), 255, dtype=np.uint8)])
    bg_blur_pil = Image.fromarray(bg_card, "RGB").filter(ImageFilter.GaussianBlur(radius=max(0.5, depth["blurL1"] * 1.15)))
    bg_rgba_blur = np.dstack([np.array(bg_blur_pil, dtype=np.uint8), np.full((poster_h, poster_w), 255, dtype=np.uint8)])

    l1_sharp_pre = to_premultiplied(bg_rgba_sharp)
    l1_blur_pre = to_premultiplied(bg_rgba_blur)
    fg_pre_list = [to_premultiplied(fg) for fg in fg_cards]
    touches_bottom = bool(frame_meta.get("touches_bottom", False))
    particle_sys = hfx.build_holiday_particle_system(poster_w, poster_h, theme_key, cfg["snow_intensity"]) if snow_on else None

    hero_norm = ((-1.0 + 2.0 * (hero_idx - 1) / max(1, n_layers - 1)) * photo_z_scale)

    def synthesize_frame(t: float) -> np.ndarray:
        st = tl.evaluate(t)
        frame = stage_base_u8.copy()
        rig_scale = st["rigScale"]
        rim_op = 0.54 * st["explode"]
        pan_x, pan_y = st["panX"], st["panY"]
        rx, ry, rz = st["rotX"], st["rotY"], st["rotZ"]

        if canvas_mode != "fullbleed":
            l1_base_z = (0 - len(plate_specs) * 0.5) * 2.5 + plate_specs[0]["norm"] * (depth["explodeSpan"] * 0.5) * st["explode"] - 14.0
            spad = 76
            sh_corners = project_plate_corners(
                poster_w + spad * 2, poster_h + spad * 2, vid_w, vid_h,
                l1_base_z, rig_scale, rx, ry, rz, pan_x, pan_y,
            )
            warp_and_composite_plate(frame, card_shadow_premult, sh_corners)

        hero_sc = 1.10 + depth["dollyFg"] * ((hero_norm + 1.0) * 0.5) * st["dolly"]

        for p_idx, p in enumerate(plate_specs):
            base_z = (p_idx - len(plate_specs) * 0.5) * 2.5
            z_val = base_z + p["norm"] * (depth["explodeSpan"] * 0.5) * st["explode"]
            tx = st["camX"] * depth["maxX"] * p["norm"]
            ty = st["camY"] * depth["maxY"] * p["norm"]

            if p["kind"] == "image":
                l_idx = p["layer_idx"]
                if l_idx == 1:
                    b_blend = min(1.0, max(0.0, st["blurL1"] / max(0.01, depth["blurL1"])))
                    if b_blend <= 0.03:
                        src_pre = l1_sharp_pre
                    elif b_blend >= 0.97:
                        src_pre = l1_blur_pre
                    elif HAS_CV2:
                        src_pre = cv2.addWeighted(l1_sharp_pre, 1.0 - b_blend, l1_blur_pre, b_blend, 0.0)
                    else:
                        w_i = int(round(b_blend * 255))
                        src_pre = ((l1_sharp_pre.astype(np.uint16) * (255 - w_i) + l1_blur_pre.astype(np.uint16) * w_i + 127) // 255).astype(np.uint8)
                    sc = 1.10 + depth["dollyBg"] * st["dolly"]
                    eff_ty = max(-poster_h * (sc - 1.0) * 0.48, ty) if touches_bottom else ty
                    lev_r = 0.0
                else:
                    src_pre = fg_pre_list[l_idx - 2]
                    sc = 1.10 + depth["dollyFg"] * ((p["norm"] + 1.0) * 0.5) * st["dolly"]
                    if p["is_hero"] and cfg["levitate_hero"]:
                        lev_y = math.sin(st["levPhase"]) * depth["levY"]
                        lev_r = math.cos(st["levPhase"] * 0.7) * depth["levRot"]
                    else:
                        lev_y, lev_r = 0.0, 0.0
                    eff_ty = max(-poster_h * (sc - 1.0) * 0.48, ty + lev_y) if touches_bottom else (ty + lev_y)
                layer_rim_op = max(0.24, rim_op) if (l_idx == 1 and canvas_mode != "fullbleed") else rim_op
                plate_buf = transform_image_layer_into_plate(src_pre, card_mask_u8, tx, eff_ty, sc, lev_r, rim_premult, layer_rim_op, radius_px)
                corners = project_plate_corners(poster_w, poster_h, vid_w, vid_h, z_val, rig_scale, rx, ry, rz, pan_x, pan_y)
                warp_and_composite_plate(frame, plate_buf, corners)

            elif p["kind"] == "snow_back" and particle_sys is not None:
                plate_buf = render_particle_plane(poster_w, poster_h, particle_sys["back"], particle_sys["sprites"], t, tx, ty)
                apply_card_mask_and_rim_inplace(plate_buf, card_mask_u8, None, 0.0, radius_px)
                corners = project_plate_corners(poster_w, poster_h, vid_w, vid_h, z_val, rig_scale, rx, ry, rz, pan_x, pan_y)
                warp_and_composite_plate(frame, plate_buf, corners)

            elif p["kind"] == "doodle_back":
                d_pre = back_doodle_cv.evaluate_at(t)
                eff_ty = max(-poster_h * (hero_sc - 1.0) * 0.48, ty) if touches_bottom else ty
                plate_buf = transform_image_layer_into_plate(d_pre, card_mask_u8, tx, eff_ty, hero_sc, 0.0, rim_premult, rim_op * 0.75, radius_px)
                corners = project_plate_corners(poster_w, poster_h, vid_w, vid_h, z_val, rig_scale, rx, ry, rz, pan_x, pan_y)
                warp_and_composite_plate(frame, plate_buf, corners)

            elif p["kind"] == "doodle_front":
                d_pre = front_doodle_cv.evaluate_at(t)
                eff_ty = max(-poster_h * (hero_sc - 1.0) * 0.48, ty) if touches_bottom else ty
                plate_buf = transform_image_layer_into_plate(d_pre, card_mask_u8, tx, eff_ty, hero_sc, 0.0, rim_premult, rim_op, radius_px)
                corners = project_plate_corners(poster_w, poster_h, vid_w, vid_h, z_val, rig_scale, rx, ry, rz, pan_x, pan_y)
                warp_and_composite_plate(frame, plate_buf, corners)

            elif p["kind"] == "doodle_border" and border_doodle_cv is not None:
                plate_buf = border_doodle_cv.evaluate_at(t).copy()
                apply_card_mask_and_rim_inplace(plate_buf, card_mask_u8, rim_premult, rim_op * 0.90, radius_px)
                corners = project_plate_corners(poster_w, poster_h, vid_w, vid_h, z_val, rig_scale, rx, ry, rz, pan_x, pan_y)
                warp_and_composite_plate(frame, plate_buf, corners)

            elif p["kind"] == "snow_front" and particle_sys is not None:
                fw, fh = particle_sys["front_size"]
                plate_buf = render_particle_plane(fw, fh, particle_sys["front"], particle_sys["sprites"], t, tx, ty)
                corners = project_plate_corners(fw, fh, vid_w, vid_h, z_val, rig_scale, rx, ry, rz, pan_x, pan_y)
                warp_and_composite_plate(frame, plate_buf, corners)

        return frame

    # 10. Encode 60fps H.264 MP4 & Extract 6 Cinema + Stroke-Drawing Highlights QA Keyframes
    qa_times = [
        round(0.95 * s_f, 2),   # Act 1: Live hand-drawing of topper star + upper rings + "Me..."
        round(2.50 * s_f, 2),   # Act 1->2: Full Human Christmas Tree + "Merry Christmas" finished drawing
        round(3.85 * s_f, 2),   # Act 2: Push-in +15 deg right cinema bank
        round(6.65 * s_f, 2),   # Act 3: Left-low -24.5 deg 3D spatial doodle showcase
        round(8.20 * s_f, 2),   # Act 3: Right-high +17.5 deg counter-orbit showcase
        round(9.75 * s_f, 2),   # Act 4: Hero cover lock-in
    ]
    qa_keyframes_path = work_dir / "qa_keyframes.png"
    final_mp4_path = outputs_dir / "final.mp4"
    ffmpeg_bin = locate_ffmpeg()

    if ffmpeg_bin is None:
        captured = [(qt, synthesize_frame(qt)) for qt in qa_times]
        save_keyframes_qa_sheet(qa_keyframes_path, captured)
        resp = {
            "status": "needs_hyperframes_render",
            "bundle": {
                "path": str(bundle_dir),
                "relative_path": artifact_relative_path(bundle_dir),
                "entry_html": bundle_meta["entry_html"],
            },
            "render_params": {
                "Video": {"Quality": "standard"},
                "Output": {"Format": "mp4", "Fps": cfg["fps"]},
            },
            "qa": {
                "keyframes_sheet": str(qa_keyframes_path),
                "keyframes_relative_path": artifact_relative_path(qa_keyframes_path),
                "layers_sheet": str(qa_layers_path),
                "layers_relative_path": artifact_relative_path(qa_layers_path),
            },
            "visual_review": "not_performed",
        }
        return resp, 0

    total_frames = max(1, int(round(dur * cfg["fps"])))
    qa_frame_indices = {min(total_frames - 1, max(0, int(round(qt * cfg["fps"])))): qt for qt in qa_times}
    captured_frames: list[tuple[float, np.ndarray]] = []

    ff_cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{vid_w}x{vid_h}",
        "-pix_fmt", "rgb24",
        "-r", str(cfg["fps"]),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(final_mp4_path),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f_idx in range(total_frames):
            t_sec = f_idx / float(cfg["fps"])
            rgb = synthesize_frame(t_sec)
            proc.stdin.write(rgb.tobytes())
            if f_idx in qa_frame_indices:
                captured_frames.append((qa_frame_indices[f_idx], rgb))
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
    except Exception as exc:
        proc.kill()
        raise RenderError("VIDEO_ENCODE_FAILED", f"FFmpeg video encoding failed: {exc}") from exc

    if ret != 0 or not final_mp4_path.exists() or final_mp4_path.stat().st_size < 1024:
        err_msg = stderr_bytes.decode("utf-8", errors="replace")[-400:]
        raise RenderError("VIDEO_ENCODE_FAILED", f"FFmpeg exited with code {ret}: {err_msg}")

    save_keyframes_qa_sheet(qa_keyframes_path, captured_frames)

    report = {
        "status": "success",
        "artifact": {
            "path": str(final_mp4_path),
            "relative_path": artifact_relative_path(final_mp4_path),
            "format": "mp4",
            "canvas": [vid_w, vid_h],
            "poster_card": [poster_w, poster_h],
            "fps": cfg["fps"],
            "duration": dur,
            "bytes": final_mp4_path.stat().st_size,
        },
        "qa": {
            "keyframes_sheet": str(qa_keyframes_path),
            "keyframes_relative_path": artifact_relative_path(qa_keyframes_path),
            "layers_sheet": str(qa_layers_path),
            "layers_relative_path": artifact_relative_path(qa_layers_path),
        },
        "bundle": {
            "path": str(bundle_dir),
            "relative_path": artifact_relative_path(bundle_dir),
        },
        "composition": {
            "doodle_style": resolved_style,
            "christmas_border": cfg["christmas_border"],
            "title_text": cfg["title_text"],
            "note_text": cfg["note_text"],
            "canvas_mode": canvas_mode,
            "stage_theme": theme_key,
            "snow_intensity": cfg["snow_intensity"],
            "depth_intensity": cfg["depth_intensity"],
            "motion_style": cfg["motion_style"],
            "perspective_px": CINEMA_PERSPECTIVE,
            "explode_plates": cfg["explode_plates"],
            "layers_count": n_layers,
            "plates_count": len(plate_specs),
            "hero_layer": hero_idx,
            "framing": frame_meta,
        },
        "checks": {
            "glyph_coverage": "ok",
            "pixel_locked_foreground": True,
            "external_network_urls": 0,
            "border_trimmed": border_trimmed,
            "layers": layer_stats,
        },
        "background": bg_meta,
        "segmentation": {"source": segmentation_source, "foreground_planes": len(fg_cards)},
        "visual_review": "not_performed",
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report, 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3D Hand-Drawn Christmas Doodle Cinema Motion Poster in one fixed command.")
    parser.add_argument("--out", required=True, help="Output task directory inside sandbox workspace")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config-json", help="Inline JSON configuration object")
    group.add_argument("--config", help="Path to JSON file, or '-' for stdin")
    args = parser.parse_args()

    out_dir = Path(args.out).expanduser()
    out_dir = out_dir.resolve() if out_dir.is_absolute() else (Path.cwd() / out_dir).resolve()

    try:
        if args.config_json is not None:
            try:
                raw_data = json.loads(args.config_json)
            except ValueError as exc:
                raise RenderError("INVALID_CONFIG", f"Malformed --config-json: {exc}", "Pass a valid single-quoted JSON object.") from exc
            base_dir = Path.cwd()
        else:
            if args.config == "-":
                raw_text, base_dir = sys.stdin.read(), Path.cwd()
            else:
                cfg_path = Path(args.config).expanduser().resolve()
                raw_text, base_dir = cfg_path.read_text(encoding="utf-8"), cfg_path.parent
            try:
                raw_data = json.loads(raw_text)
            except ValueError as exc:
                raise RenderError("INVALID_CONFIG", f"Malformed JSON config: {exc}") from exc

        cfg = validate_and_normalize_config(raw_data, base_dir)
        result, code = run_pipeline(cfg, out_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(code)
    except (RenderError, lb.LayerError) as err:
        fail_payload = {
            "status": "failed",
            "error": {
                "code": err.code,
                "message": err.message,
                "remedy": err.remedy,
                "details": err.details,
            },
        }
        print(json.dumps(fail_payload, ensure_ascii=False, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
