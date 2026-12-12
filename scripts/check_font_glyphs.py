#!/usr/bin/env python3
"""Offline SIL OFL font catalog resolver and Unicode cmap glyph coverage checker."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
FONTS_DIR = ROOT / "assets" / "fonts"

# Canonical bundled SIL OFL 1.1 TTF files in assets/fonts/
BUNDLED_FILES = {
    "PlayfairDisplay-Black": "PlayfairDisplay-Black.ttf",
    "CormorantGaramond-Bold": "CormorantGaramond-Bold.ttf",
    "Cinzel-Bold": "Cinzel-Bold.ttf",
    "Syne-ExtraBold": "Syne-ExtraBold.ttf",
    "ArchivoBlack-Regular": "ArchivoBlack-Regular.ttf",
    "Oswald-Bold": "Oswald-Bold.ttf",
    "BebasNeue-Regular": "BebasNeue-Regular.ttf",
    "Orbitron-Black": "Orbitron-Black.ttf",
    "Inter-SemiBold": "Inter-SemiBold.ttf",
    "Inter-ExtraBold": "Inter-ExtraBold.ttf",
    "Montserrat-Bold": "Montserrat-Bold.ttf",
    "SpaceGrotesk-Bold": "SpaceGrotesk-Bold.ttf",
    "JetBrainsMono-Bold": "JetBrainsMono-Bold.ttf",
    "IBMPlexMono-SemiBold": "IBMPlexMono-SemiBold.ttf",
    "NotoSansSC-Bold": "NotoSansSC-Bold.ttf",
    "NotoSansSC-Black": "NotoSansSC-Black.ttf",
    "NotoSerifSC-Bold": "NotoSerifSC-Bold.ttf",
    "ZCOOLXiaoWei-Regular": "ZCOOLXiaoWei-Regular.ttf",
}

STYLE_PRESETS = {
    "editorial": {
        "display": "Playfair Display",
        "spec": "Montserrat",
        "mono": "JetBrains Mono",
        "chinese": "Noto Serif SC",
    },
    "luxury": {
        "display": "Cormorant Garamond",
        "spec": "Montserrat",
        "mono": "IBM Plex Mono",
        "chinese": "Noto Serif SC",
    },
    "beauty": {
        "display": "Cinzel",
        "spec": "Montserrat",
        "mono": "IBM Plex Mono",
        "chinese": "Noto Serif SC",
    },
    "streetwear": {
        "display": "Syne",
        "spec": "Space Grotesk",
        "mono": "JetBrains Mono",
        "chinese": "Noto Sans SC Black",
    },
    "athletic": {
        "display": "Bebas Neue",
        "spec": "Oswald",
        "mono": "JetBrains Mono",
        "chinese": "Noto Sans SC Black",
    },
    "industrial": {
        "display": "Oswald",
        "spec": "Space Grotesk",
        "mono": "JetBrains Mono",
        "chinese": "Noto Sans SC",
    },
    "tech3c": {
        "display": "Orbitron",
        "spec": "Inter",
        "mono": "IBM Plex Mono",
        "chinese": "Noto Sans SC",
    },
    "minimal": {
        "display": "Inter ExtraBold",
        "spec": "Inter",
        "mono": "IBM Plex Mono",
        "chinese": "Noto Sans SC",
    },
    "guochao": {
        "display": "Cinzel",
        "spec": "Montserrat",
        "mono": "JetBrains Mono",
        "chinese": "ZCOOL XiaoWei",
    },
}

# Maps all 50 commercial catalog names & common aliases deterministically to bundled OFL TTFs
FAMILY_ALIASES = {
    # Luxury / Editorial Serifs
    "playfair display": ("PlayfairDisplay-Black", "Playfair Display"),
    "dm serif display": ("PlayfairDisplay-Black", "Playfair Display"),
    "bodoni moda": ("PlayfairDisplay-Black", "Playfair Display"),
    "prata": ("PlayfairDisplay-Black", "Playfair Display"),
    "abril fatface": ("PlayfairDisplay-Black", "Playfair Display"),
    "yeseva one": ("PlayfairDisplay-Black", "Playfair Display"),
    "libre baskerville": ("CormorantGaramond-Bold", "Cormorant Garamond"),
    "eb garamond": ("CormorantGaramond-Bold", "Cormorant Garamond"),
    "cormorant garamond": ("CormorantGaramond-Bold", "Cormorant Garamond"),
    "cormorant": ("CormorantGaramond-Bold", "Cormorant Garamond"),
    "lora": ("CormorantGaramond-Bold", "Cormorant Garamond"),
    "instrument serif": ("CormorantGaramond-Bold", "Cormorant Garamond"),
    "fraunces": ("PlayfairDisplay-Black", "Playfair Display"),
    "cinzel": ("Cinzel-Bold", "Cinzel"),
    "cinzel decorative": ("Cinzel-Bold", "Cinzel"),
    "marcellus": ("Cinzel-Bold", "Cinzel"),
    "forum": ("Cinzel-Bold", "Cinzel"),
    "philosopher": ("Cinzel-Bold", "Cinzel"),
    # Streetwear & Wide Display
    "syne": ("Syne-ExtraBold", "Syne"),
    "unbounded": ("Syne-ExtraBold", "Syne"),
    "bricolage grotesque": ("Syne-ExtraBold", "Syne"),
    "dela gothic one": ("ArchivoBlack-Regular", "Archivo Black"),
    "archivo black": ("ArchivoBlack-Regular", "Archivo Black"),
    "rubik mono one": ("ArchivoBlack-Regular", "Archivo Black"),
    "climate crisis": ("ArchivoBlack-Regular", "Archivo Black"),
    "righteous": ("Syne-ExtraBold", "Syne"),
    # Athletic / Condensed
    "oswald": ("Oswald-Bold", "Oswald"),
    "anton": ("BebasNeue-Regular", "Bebas Neue"),
    "bebas neue": ("BebasNeue-Regular", "Bebas Neue"),
    "teko": ("BebasNeue-Regular", "Bebas Neue"),
    "barlow condensed": ("Oswald-Bold", "Oswald"),
    "fjalla one": ("Oswald-Bold", "Oswald"),
    "league gothic": ("BebasNeue-Regular", "Bebas Neue"),
    "big shoulders display": ("BebasNeue-Regular", "Bebas Neue"),
    "archivo narrow": ("Oswald-Bold", "Oswald"),
    "russo one": ("ArchivoBlack-Regular", "Archivo Black"),
    # 3C Tech & Futuristic
    "orbitron": ("Orbitron-Black", "Orbitron"),
    "audiowide": ("Orbitron-Black", "Orbitron"),
    "michroma": ("Orbitron-Black", "Orbitron"),
    "chakra petch": ("Orbitron-Black", "Orbitron"),
    "exo 2": ("SpaceGrotesk-Bold", "Space Grotesk"),
    "rajdhani": ("SpaceGrotesk-Bold", "Space Grotesk"),
    "syncopate": ("Orbitron-Black", "Orbitron"),
    # Minimal Neo-Grotesk & Geometric Sans
    "inter": ("Inter-SemiBold", "Inter"),
    "inter extrabold": ("Inter-ExtraBold", "Inter ExtraBold"),
    "plus jakarta sans": ("Inter-ExtraBold", "Inter ExtraBold"),
    "dm sans": ("Inter-SemiBold", "Inter"),
    "manrope": ("Inter-SemiBold", "Inter"),
    "outfit": ("Montserrat-Bold", "Montserrat"),
    "urbanist": ("Montserrat-Bold", "Montserrat"),
    "poppins": ("Montserrat-Bold", "Montserrat"),
    "montserrat": ("Montserrat-Bold", "Montserrat"),
    "raleway": ("Montserrat-Bold", "Montserrat"),
    "jost": ("Montserrat-Bold", "Montserrat"),
    "work sans": ("Inter-SemiBold", "Inter"),
    "space grotesk": ("SpaceGrotesk-Bold", "Space Grotesk"),
    # Technical Monospace
    "jetbrains mono": ("JetBrainsMono-Bold", "JetBrains Mono"),
    "ibm plex mono": ("IBMPlexMono-SemiBold", "IBM Plex Mono"),
    "space mono": ("JetBrainsMono-Bold", "JetBrains Mono"),
    "fira code": ("JetBrainsMono-Bold", "JetBrains Mono"),
    "source code pro": ("IBMPlexMono-SemiBold", "IBM Plex Mono"),
    "azeret mono": ("JetBrainsMono-Bold", "JetBrains Mono"),
    # Chinese Commercial Families
    "noto sans sc": ("NotoSansSC-Bold", "Noto Sans SC"),
    "noto sans sc black": ("NotoSansSC-Black", "Noto Sans SC Black"),
    "source han sans sc": ("NotoSansSC-Bold", "Noto Sans SC"),
    "pingfang sc": ("NotoSansSC-Bold", "Noto Sans SC"),
    "noto serif sc": ("NotoSerifSC-Bold", "Noto Serif SC"),
    "source han serif sc": ("NotoSerifSC-Bold", "Noto Serif SC"),
    "songti sc": ("NotoSerifSC-Bold", "Noto Serif SC"),
    "zcool xiaowei": ("ZCOOLXiaoWei-Regular", "ZCOOL XiaoWei"),
    "zcool qingke huangyou": ("NotoSansSC-Black", "Noto Sans SC Black"),
    "ma shan zheng": ("ZCOOLXiaoWei-Regular", "ZCOOL XiaoWei"),
}


def _u16(data: bytes, offset: int) -> int:
    return struct.unpack_from(">H", data, offset)[0]


def _u32(data: bytes, offset: int) -> int:
    return struct.unpack_from(">I", data, offset)[0]


@lru_cache(maxsize=32)
def supported_codepoints(font_path: Path) -> frozenset[int]:
    """Extract all supported Unicode codepoints from a TrueType/OpenType cmap table."""
    data = Path(font_path).read_bytes()
    num_tables = _u16(data, 4)
    cmap_offset = None
    for idx in range(num_tables):
        rec = 12 + idx * 16
        if data[rec : rec + 4] == b"cmap":
            cmap_offset = _u32(data, rec + 8)
            break
    if cmap_offset is None:
        raise ValueError(f"Font {font_path} has no cmap table")

    sub_count = _u16(data, cmap_offset + 2)
    codepoints: set[int] = set()
    for idx in range(sub_count):
        rec = cmap_offset + 4 + idx * 8
        platform = _u16(data, rec)
        encoding = _u16(data, rec + 2)
        sub_off = cmap_offset + _u32(data, rec + 4)
        if not (platform == 0 or (platform == 3 and encoding in (1, 10))):
            continue
        fmt = _u16(data, sub_off)
        if fmt == 4:
            length = _u16(data, sub_off + 2)
            tbl = data[sub_off : sub_off + length]
            seg_count = _u16(tbl, 6) // 2
            end_off = 14
            start_off = end_off + seg_count * 2 + 2
            delta_off = start_off + seg_count * 2
            range_off = delta_off + seg_count * 2
            for s_idx in range(seg_count):
                start = _u16(tbl, start_off + s_idx * 2)
                end = _u16(tbl, end_off + s_idx * 2)
                if start == 0xFFFF and end == 0xFFFF:
                    continue
                delta = _u16(tbl, delta_off + s_idx * 2)
                rval_off = range_off + s_idx * 2
                rval = _u16(tbl, rval_off)
                if rval == 0:
                    for cp in range(start, end + 1):
                        if ((cp + delta) & 0xFFFF) != 0:
                            codepoints.add(cp)
                else:
                    for cp in range(start, end + 1):
                        goff = rval_off + rval + (cp - start) * 2
                        if goff + 2 <= len(tbl):
                            g = _u16(tbl, goff)
                            if g != 0 and ((g + delta) & 0xFFFF) != 0:
                                codepoints.add(cp)
        elif fmt == 12:
            n_groups = _u32(data, sub_off + 12)
            off = sub_off + 16
            for _ in range(n_groups):
                start = _u32(data, off)
                end = _u32(data, off + 4)
                start_gid = _u32(data, off + 8)
                for cp in range(start, min(end + 1, 0x30000)):
                    if (start_gid + cp - start) != 0:
                        codepoints.add(cp)
                off += 12
    return frozenset(codepoints)


def resolve_font(name: str, role: str = "display") -> tuple[Path, str]:
    """Resolve any font family name or alias to an existing bundled (Path, css_family_name)."""
    norm = " ".join(str(name or "").strip().lower().split())
    if norm in FAMILY_ALIASES:
        key, label = FAMILY_ALIASES[norm]
    else:
        defaults = {
            "display": ("PlayfairDisplay-Black", "Playfair Display"),
            "spec": ("Montserrat-Bold", "Montserrat"),
            "mono": ("JetBrainsMono-Bold", "JetBrains Mono"),
            "chinese": ("NotoSansSC-Bold", "Noto Sans SC"),
            "chinese_heavy": ("NotoSansSC-Black", "Noto Sans SC Black"),
        }
        key, label = defaults.get(role, defaults["spec"])
    path = FONTS_DIR / BUNDLED_FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"BUNDLED_FONT_MISSING: Expected bundled font at {path}")
    return path, label


def resolve_font_suite(font_style: str, fonts_cfg: dict | None) -> dict[str, tuple[Path, str]]:
    """Return resolved {role: (ttf_path, family_label)} for display, spec, mono, chinese, slogan."""
    preset = STYLE_PRESETS.get(str(font_style or "editorial").strip().lower(), STYLE_PRESETS["editorial"])
    cfg = fonts_cfg if isinstance(fonts_cfg, dict) else {}
    cn_name = cfg.get("chinese", preset["chinese"])
    cn_path, cn_label = resolve_font(cn_name, "chinese")
    # Heavy slogan font pairs Serif with Serif, Sans with NotoSansSC-Black
    if "serif" in cn_label.lower() or "xiaowei" in cn_label.lower():
        slogan_pair = (cn_path, cn_label)
    else:
        slogan_pair = resolve_font("Noto Sans SC Black", "chinese_heavy")

    return {
        "display": resolve_font(cfg.get("display", preset["display"]), "display"),
        "spec": resolve_font(cfg.get("spec", preset["spec"]), "spec"),
        "mono": resolve_font(cfg.get("mono", preset["mono"]), "mono"),
        "chinese": (cn_path, cn_label),
        "slogan": slogan_pair,
    }


def segment_text_runs(text: str, primary_font: Path, fallback_cjk_font: Path, extra_fallback: Path | None = None) -> tuple[list[tuple[str, Path]], list[str]]:
    """Split text into contiguous (run_str, font_path) runs with verified glyph coverage."""
    if not text:
        return [], []
    p_cps = supported_codepoints(primary_font)
    c_cps = supported_codepoints(fallback_cjk_font)
    e_cps = supported_codepoints(extra_fallback) if extra_fallback else frozenset()

    runs: list[tuple[str, Path]] = []
    missing: list[str] = []
    cur_chars: list[str] = []
    cur_font: Path | None = None

    for ch in text:
        if ch in ("\n", "\r", "\t"):
            chosen = cur_font or primary_font
        elif ord(ch) in p_cps:
            chosen = primary_font
        elif ord(ch) in c_cps:
            chosen = fallback_cjk_font
        elif extra_fallback and ord(ch) in e_cps:
            chosen = extra_fallback
        elif ch.isspace():
            chosen = cur_font or primary_font
        else:
            missing.append(ch)
            chosen = fallback_cjk_font

        if cur_font is None or chosen == cur_font:
            cur_chars.append(ch)
            cur_font = chosen
        else:
            runs.append(("".join(cur_chars), cur_font))
            cur_chars = [ch]
            cur_font = chosen

    if cur_chars and cur_font is not None:
        runs.append(("".join(cur_chars), cur_font))

    unique_missing = list(dict.fromkeys(missing))
    return runs, unique_missing


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify bundled font glyph coverage.")
    parser.add_argument("texts", nargs="+", help="Strings to check")
    parser.add_argument("--style", default="editorial", help="Font style preset")
    args = parser.parse_args()

    suite = resolve_font_suite(args.style, None)
    disp_font = suite["display"][0]
    cjk_font = suite["chinese"][0]
    fallback_sans = FONTS_DIR / BUNDLED_FILES["NotoSansSC-Bold"]

    all_missing: list[str] = []
    for t in args.texts:
        _, miss = segment_text_runs(t, disp_font, cjk_font, fallback_sans)
        all_missing.extend(miss)
    if all_missing:
        uniq = "".join(dict.fromkeys(all_missing))
        raise SystemExit(f"MISSING_GLYPHS: {uniq}")
    print("glyph_coverage=ok")


if __name__ == "__main__":
    main()
