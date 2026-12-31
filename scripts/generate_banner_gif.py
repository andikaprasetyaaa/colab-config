"""Generate the animated ColabGuardian (`colab-config`) GitHub banner GIF."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT_GIF = ROOT / "assets" / "banner.gif"
PREVIEW_PNG = ROOT / "assets" / "_banner_preview_frame.png"

W, H = 1200, 380
BG_TOP = (8, 13, 26)
BG_BOT = (15, 23, 42)
CARD_BG = (11, 18, 33)
CARD_BORDER = (38, 53, 82)
AMBER = (249, 171, 0)
ORANGE = (245, 130, 11)
CYAN = (56, 189, 248)
EMERALD = (16, 185, 129)
ROSE = (244, 63, 94)
TEXT_MAIN = (248, 250, 252)
TEXT_SUB = (148, 163, 184)
TEXT_MUTED = (100, 116, 139)


def load_font(candidates: List[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_TITLE = load_font(
    [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"], 54
)
FONT_SUB = load_font(
    [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"], 18
)
FONT_PILL = load_font(
    [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"], 13
)
FONT_BADGE = load_font(
    [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\segoeuib.ttf"], 13
)
FONT_TERM_HDR = load_font(
    [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\consola.ttf"], 13
)
FONT_TERM = load_font(
    [r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\segoeui.ttf"], 13
)
FONT_TERM_BOLD = load_font(
    [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\segoeuib.ttf"], 13
)
FONT_SMALL = load_font(
    [r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\segoeui.ttf"], 12
)


SCENES = [
    {
        "tag": "SCENE 1/4  •  VRAM GUARD",
        "accent": AMBER,
        "badge_text": "OOM AUTO-RECOVERED",
        "badge_color": EMERALD,
        "vram_start": 0.95,
        "vram_end": 0.56,
        "ram_start": 0.54,
        "ram_end": 0.52,
        "lines": [
            ("$ colab-guardian guard --vram", TEXT_SUB),
            ("! CUDA OOM on Tesla T4 (14.4 / 15.0 GB)", ROSE),
            ("> DynamicBatchTuner: micro_bs 32->16 | accum 1->2", AMBER),
            ("> Freed 5.8 GB cache (expandable_segments:True)", CYAN),
            ("+ Step recovered! Effective BS=32 | No restart", EMERALD),
        ],
    },
    {
        "tag": "SCENE 2/4  •  CROSS-RUNTIME RESUME",
        "accent": CYAN,
        "badge_text": "RUNTIME HANDOFF OK",
        "badge_color": CYAN,
        "vram_start": 0.12,
        "vram_end": 0.44,
        "ram_start": 0.30,
        "ram_end": 0.48,
        "lines": [
            ("$ guardian.resume_or_init(model, optimizer)", TEXT_SUB),
            ("! Prior T4 VM disconnected at epoch 3, step #4820", AMBER),
            ("> KernelSelector: Attached NVIDIA L4 (bf16 auto)", CYAN),
            ("> Verified ckpt_s4820.pt SHA-256 (0 corruption)", CYAN),
            ("+ Resumed exact step #4820 | 0 progress lost!", EMERALD),
        ],
    },
    {
        "tag": "SCENE 3/4  •  CGROUP RAM DEFENSE",
        "accent": EMERALD,
        "badge_text": "CRASH PREVENTED",
        "badge_color": EMERALD,
        "vram_start": 0.48,
        "vram_end": 0.45,
        "ram_start": 0.89,
        "ram_end": 0.53,
        "lines": [
            ("$ colab-guardian watchdog --ram-limit cgroup", TEXT_SUB),
            ("! Container RAM at 89% (11.3 / 12.7 GiB limit)", ROSE),
            ("> Triggered emergency atomic checkpoint @ #5100", AMBER),
            ("> Executed gc.collect() + glibc malloc_trim(0)", CYAN),
            ("+ RAM dropped to 53% | OOM-killer averted!", EMERALD),
        ],
    },
    {
        "tag": "SCENE 4/4  •  DRIVE FUSE RESILIENCE",
        "accent": ORANGE,
        "badge_text": "ATOMIC SYNC VERIFIED",
        "badge_color": EMERALD,
        "vram_start": 0.52,
        "vram_end": 0.52,
        "ram_start": 0.55,
        "ram_end": 0.54,
        "lines": [
            ("$ guardian.save_checkpoint(state, metric=0.142)", TEXT_SUB),
            ("! OSError [Errno 107] Transport endpoint dropped", ROSE),
            ("> DriveResilience: force_remount=True succeeded", AMBER),
            ("> SSD stage -> fsync -> SHA-256 -> atomic replace", CYAN),
            ("+ Drive synced cleanly | Training uninterrupted", EMERALD),
        ],
    },
]


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def make_base_background() -> Image.Image:
    """Create the static gradient + subtle grid + ambient glow base layer."""
    base = Image.new("RGBA", (W, H), (*BG_TOP, 255))
    draw = ImageDraw.Draw(base)

    # Vertical gradient
    for y in range(H):
        t = y / (H - 1)
        r = int(lerp(BG_TOP[0], BG_BOT[0], t))
        g = int(lerp(BG_TOP[1], BG_BOT[1], t))
        b = int(lerp(BG_TOP[2], BG_BOT[2], t))
        draw.line([(0, y), (W, y)], fill=(r, g, b, 255))

    # Subtle engineering dot grid
    for gx in range(28, W, 32):
        for gy in range(24, H, 32):
            draw.ellipse([gx - 1, gy - 1, gx + 1, gy + 1], fill=(51, 65, 85, 70))

    # Smooth Gaussian ambient glows (amber left, cyan right) — zero circle banding!
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.ellipse([20, 45, 220, 245], fill=(249, 171, 0, 95))
    gdraw.ellipse([780, 65, 1080, 325], fill=(56, 189, 248, 70))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=72))
    base = Image.alpha_composite(base, glow)
    return base


def draw_shield_icon(draw: ImageDraw.ImageDraw, cx: int, cy: int, pulse: float) -> None:
    """Draw a sleek Colab-amber & emerald shield badge with infinity continuity mark."""
    # Outer glow ring
    ring_alpha = int(60 + 50 * pulse)
    draw.ellipse([cx - 38, cy - 38, cx + 38, cy + 38], outline=(249, 171, 0, ring_alpha), width=2)

    # Shield polygon
    pts = [
        (cx, cy - 30),
        (cx + 26, cy - 19),
        (cx + 23, cy + 8),
        (cx, cy + 31),
        (cx - 23, cy + 8),
        (cx - 26, cy - 19),
    ]
    draw.polygon(pts, fill=(23, 33, 56, 255), outline=AMBER)
    draw.line(pts + [pts[0]], fill=AMBER, width=3)

    # Inner Colab continuity rings (two interlocked arcs)
    draw.ellipse([cx - 14, cy - 9, cx + 2, cy + 7], outline=AMBER, width=3)
    draw.ellipse([cx - 2, cy - 9, cx + 14, cy + 7], outline=CYAN, width=3)
    # Center healthy pulse dot
    draw.ellipse([cx - 3, cy - 4, cx + 3, cy + 2], fill=EMERALD)


def draw_meter(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    label: str,
    ratio: float,
    high_warn: float = 0.80,
) -> None:
    ratio = max(0.02, min(1.0, ratio))
    color = ROSE if ratio >= high_warn else (AMBER if ratio >= 0.68 else EMERALD)
    draw.text((x, y), f"{label}", font=FONT_SMALL, fill=TEXT_SUB)
    pct_txt = f"{int(round(ratio * 100)):2d}%"
    draw.text((x + w - 30, y), pct_txt, font=FONT_SMALL, fill=color)
    bar_y = y + 18
    draw.rounded_rectangle([x, bar_y, x + w, bar_y + 8], radius=4, fill=(30, 41, 59, 255))
    fill_w = max(8, int(w * ratio))
    draw.rounded_rectangle([x, bar_y, x + fill_w, bar_y + 8], radius=4, fill=(*color, 255))


def render_frame(base: Image.Image, scene_idx: int, step_in_scene: int, steps_per_scene: int, global_step: int, total_frames: int) -> Image.Image:
    frame = base.copy()
    draw = ImageDraw.Draw(frame, "RGBA")
    scene = SCENES[scene_idx]
    t = step_in_scene / max(1, steps_per_scene - 1)
    pulse = 0.5 + 0.5 * math.sin(2.0 * math.pi * (global_step / total_frames) * 4.0)

    # Outer frame border
    draw.rounded_rectangle(
        [8, 8, W - 9, H - 9], radius=18, outline=(51, 65, 85, 190), width=2
    )
    # Subtle animated top accent bar
    bar_x = int(lerp(40, W - 260, (global_step / total_frames)))
    draw.rounded_rectangle([bar_x, 8, bar_x + 220, 11], radius=2, fill=(*scene["accent"], 230))

    # --- LEFT HERO COLUMN ---
    # Top pill badge
    draw.rounded_rectangle(
        [44, 40, 398, 68],
        radius=14,
        fill=(22, 33, 54, 240),
        outline=(56, 189, 248, 120),
        width=1,
    )
    dot_col = EMERALD if pulse > 0.35 else CYAN
    draw.ellipse([58, 49, 68, 59], fill=(*dot_col, 255))
    draw.text((78, 46), "COLAB-CONFIG  •  RESILIENCE ENGINE", font=FONT_BADGE, fill=CYAN)

    # Shield logo + Title (exact kerning via textbbox)
    draw_shield_icon(draw, 80, 126, pulse)
    draw.text((130, 88), "Colab", font=FONT_TITLE, fill=AMBER)
    colab_w = draw.textbbox((130, 88), "Colab", font=FONT_TITLE)[2]
    draw.text((colab_w + 2, 88), "Guardian", font=FONT_TITLE, fill=TEXT_MAIN)

    # Subtitle (2 crisp lines)
    draw.text(
        (46, 174),
        "Automated Kernel Selection, Anti-OOM VRAM/RAM/Disk",
        font=FONT_SUB,
        fill=(226, 232, 240),
    )
    draw.text(
        (46, 200),
        "Guards & Seamless Cross-Runtime Auto-Resume.",
        font=FONT_SUB,
        fill=TEXT_SUB,
    )

    # 3 Feature pills
    pills = [
        ("SHA-256 Auto-Resume", EMERALD),
        ("CUDA OOM Backoff", AMBER),
        ("Drive Errno 107 Heal", CYAN),
    ]
    px = 46
    for label, col in pills:
        bbox = draw.textbbox((0, 0), label, font=FONT_PILL)
        tw = bbox[2] - bbox[0]
        pw = tw + 26
        draw.rounded_rectangle(
            [px, 248, px + pw, 278],
            radius=15,
            fill=(17, 26, 46, 245),
            outline=(*col, 170),
            width=1,
        )
        draw.ellipse([px + 10, 260, px + 16, 266], fill=(*col, 255))
        draw.text((px + 22, 255), label, font=FONT_PILL, fill=TEXT_MAIN)
        px += pw + 10

    # Metrics strip + repo link
    draw.text(
        (46, 304),
        "202 Live-Scraped Colab Issues Solved  •  Zero Hard Deps  •  Python 3.9+",
        font=FONT_SMALL,
        fill=TEXT_MUTED,
    )
    draw.text(
        (46, 330),
        "github.com/andikaprasetyaaa/colab-config",
        font=FONT_TERM_BOLD,
        fill=AMBER,
    )

    # --- RIGHT LIVE TELEMETRY TERMINAL CARD ---
    cx1, cy1, cx2, cy2 = 626, 36, 1158, 344
    draw.rounded_rectangle(
        [cx1, cy1, cx2, cy2],
        radius=14,
        fill=(*CARD_BG, 248),
        outline=(*CARD_BORDER, 255),
        width=2,
    )
    # Header bar
    draw.rounded_rectangle(
        [cx1 + 1, cy1 + 1, cx2 - 1, cy1 + 36],
        radius=13,
        fill=(18, 28, 48, 255),
    )
    draw.rectangle([cx1 + 1, cy1 + 22, cx2 - 1, cy1 + 36], fill=(18, 28, 48, 255))
    draw.line([(cx1 + 1, cy1 + 36), (cx2 - 1, cy1 + 36)], fill=(*CARD_BORDER, 255), width=1)

    # Window dots
    draw.ellipse([cx1 + 16, cy1 + 13, cx1 + 26, cy1 + 23], fill=(239, 68, 68, 230))
    draw.ellipse([cx1 + 32, cy1 + 13, cx1 + 42, cy1 + 23], fill=(245, 158, 11, 230))
    draw.ellipse([cx1 + 48, cy1 + 13, cx1 + 58, cy1 + 23], fill=(16, 185, 129, 230))

    draw.text((cx1 + 74, cy1 + 11), scene["tag"], font=FONT_TERM_HDR, fill=scene["accent"])

    # Live status pill in header right (high-contrast dark tint fill + bright label)
    status_ready = step_in_scene >= 7
    st_text = scene["badge_text"] if status_ready else "MONITORING..."
    st_col = scene["badge_color"] if status_ready else AMBER
    pill_fill = (
        int(lerp(CARD_BG[0], st_col[0], 0.22)),
        int(lerp(CARD_BG[1], st_col[1], 0.22)),
        int(lerp(CARD_BG[2], st_col[2], 0.22)),
        255,
    )
    pill_text_col = (
        min(255, st_col[0] + 95),
        min(255, st_col[1] + 95),
        min(255, st_col[2] + 95),
    )
    sbbox = draw.textbbox((0, 0), st_text, font=FONT_SMALL)
    sw = (sbbox[2] - sbbox[0]) + 20
    draw.rounded_rectangle(
        [cx2 - sw - 12, cy1 + 8, cx2 - 12, cy1 + 28],
        radius=10,
        fill=pill_fill,
        outline=(*st_col, 220),
        width=1,
    )
    draw.text((cx2 - sw - 2, cy1 + 11), st_text, font=FONT_SMALL, fill=pill_text_col)

    # Animated meters row
    meter_progress = max(0.0, min(1.0, (step_in_scene - 3) / 5.0))
    vram_ratio = lerp(scene["vram_start"], scene["vram_end"], meter_progress)
    ram_ratio = lerp(scene["ram_start"], scene["ram_end"], meter_progress)
    draw_meter(draw, cx1 + 20, cy1 + 50, 232, "GPU VRAM", vram_ratio, high_warn=0.82)
    draw_meter(draw, cx1 + 276, cy1 + 50, 236, "CGROUP RAM", ram_ratio, high_warn=0.82)

    draw.line([(cx1 + 18, cy1 + 92), (cx2 - 18, cy1 + 92)], fill=(30, 41, 59, 255), width=1)

    # Progressive terminal log lines
    visible_lines = min(len(scene["lines"]), 1 + (step_in_scene // 2))
    ly = cy1 + 106
    for i in range(visible_lines):
        text, color = scene["lines"][i]
        font = FONT_TERM_BOLD if i == len(scene["lines"]) - 1 else FONT_TERM
        draw.text((cx1 + 20, ly), text, font=font, fill=color)
        ly += 34

    # Blinking cursor at bottom of terminal
    if step_in_scene % 2 == 0 and visible_lines < len(scene["lines"]):
        draw.rectangle([cx1 + 20, ly + 2, cx1 + 29, ly + 16], fill=(*CYAN, 220))

    # Bottom scene progress dots inside card
    dot_start_x = cx1 + 20
    for s_idx in range(len(SCENES)):
        dw = 28 if s_idx == scene_idx else 10
        dcol = scene["accent"] if s_idx == scene_idx else (51, 65, 85)
        draw.rounded_rectangle(
            [dot_start_x, cy2 - 20, dot_start_x + dw, cy2 - 14],
            radius=3,
            fill=(*dcol, 255),
        )
        dot_start_x += dw + 8

    # Right footer telemetry tag
    draw.text(
        (cx2 - 178, cy2 - 24),
        "SHA-256 ATOMIC  •  ALIVE",
        font=FONT_SMALL,
        fill=TEXT_MUTED,
    )

    return frame.convert("RGB")


def main() -> int:
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    base = make_base_background()

    steps_per_scene = 14
    total_frames = len(SCENES) * steps_per_scene
    frames: List[Image.Image] = []
    durations: List[int] = []

    g_step = 0
    for s_idx in range(len(SCENES)):
        for local in range(steps_per_scene):
            img = render_frame(base, s_idx, local, steps_per_scene, g_step, total_frames)
            frames.append(img)
            # Hold final completed line of each scene longer so readers can read comfortably
            durations.append(480 if local == steps_per_scene - 1 else 155)
            g_step += 1

    # Quantize with adaptive palette for crisp text + small GitHub-friendly GIF size
    palettized = [
        f.quantize(colors=160, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        for f in frames
    ]
    palettized[0].save(
        OUT_GIF,
        save_all=True,
        append_images=palettized[1:],
        optimize=True,
        duration=durations,
        loop=0,
    )
    size_kb = OUT_GIF.stat().st_size / 1024.0
    print(f"[Banner] Saved {OUT_GIF} ({len(frames)} frames, {size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
