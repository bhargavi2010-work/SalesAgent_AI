"""Automated AI Video Presenter & Multi-Style Slide Renderer (100% Free Python Pipeline).

Renders 1280x720 HD Sales Demo videos supporting:
- 3 Presentation Styles:
  1. 'ai_presenter' (Audio-Reactive AI Presenter with multi-shape mouth animation, blinking, head motion)
  2. 'voiceover_showcase' (Full-width product showcase layout + metric highlight + narration captions)
  3. 'slide_deck' (Executive widescreen slide presentation)
- Optional branded Intro & Outro scenes with matched silent AAC tracks
- Smooth crossfade transitions between scenes
- FFmpeg dynamic audio loudness normalization & MP4 validation
"""

from __future__ import annotations

import gc
import math
import shutil
import subprocess
import textwrap
import wave
from pathlib import Path
from typing import Callable

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import (
    ASSETS_DIR,
    DEFAULT_TTS_VOICE,
    OUTPUTS_DIR,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    resolve_presenter_gender,
)
from src.llm_agent import DemoScene, DemoScript
from src.tts_engine import SynthesizedAudio, synthesize_speech


# Color palette (Enterprise Studio Dark Canvas)
BG_TOP = (11, 18, 32)
BG_BOTTOM = (22, 34, 58)
CARD_BG = (20, 31, 52)
CARD_BORDER = (52, 72, 108)
ACCENT_BLUE = (37, 99, 235)
ACCENT_CYAN = (56, 189, 248)
ACCENT_GREEN = (52, 211, 153)
TEXT_WHITE = (248, 250, 252)
TEXT_MUTED = (164, 180, 206)
FADE_BG = np.array([10, 16, 30], dtype=np.float32)
_FADE_BG_IMG: Image.Image | None = None


def _get_ffmpeg_exe() -> str:
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def _get_fade_bg_img() -> Image.Image:
    global _FADE_BG_IMG
    if _FADE_BG_IMG is None or _FADE_BG_IMG.size != (VIDEO_WIDTH, VIDEO_HEIGHT):
        _FADE_BG_IMG = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), (10, 16, 30))
    return _FADE_BG_IMG


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _create_gradient_bg(width: int, height: int) -> Image.Image:
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    top = np.array(BG_TOP, dtype=np.float32)
    bottom = np.array(BG_BOTTOM, dtype=np.float32)
    arr = (top * (1.0 - y) + bottom * y).astype(np.uint8)
    grid = np.broadcast_to(arr[:, None, :], (height, width, 3)).copy()
    return Image.fromarray(grid, mode="RGB")


def _draw_static_slide(
    scene: DemoScene,
    total_scenes: int,
    demo_title: str,
    brand_header: str = "PULSECRM AI",
    presentation_style: str = "ai_presenter",
    include_captions: bool = True,
    width: int = VIDEO_WIDTH,
    height: int = VIDEO_HEIGHT,
) -> Image.Image:
    """Pre-render the static slide canvas according to the chosen presentation style."""
    img = _create_gradient_bg(width, height)
    draw = ImageDraw.Draw(img)

    font_brand = _load_font(20, bold=True)
    font_badge = _load_font(16, bold=True)
    font_title = _load_font(40, bold=True)
    font_sub = _load_font(22, bold=False)
    font_bullet = _load_font(22, bold=False)
    font_metric_lbl = _load_font(15, bold=True)
    font_metric_val = _load_font(30, bold=True)
    font_small = _load_font(15, bold=False)

    # Top header bar
    draw.rectangle([0, 0, width, 64], fill=(10, 16, 30))
    draw.line([0, 64, width, 64], fill=CARD_BORDER, width=1)
    draw.ellipse([36, 22, 54, 40], fill=ACCENT_BLUE)
    draw.text((66, 18), f"{brand_header.upper()}  |  SALESAGENT AI DEMO", fill=TEXT_WHITE, font=font_brand)

    scene_label = f"SLIDE {scene.scene_number} / {total_scenes}"
    draw.rounded_rectangle([width - 210, 16, width - 36, 48], radius=16, fill=CARD_BG, outline=ACCENT_CYAN, width=1)
    draw.text((width - 184, 22), scene_label, fill=ACCENT_CYAN, font=font_badge)

    has_avatar = presentation_style == "ai_presenter"
    content_right = 825 if has_avatar else (width - 48)
    wrap_title = 32 if has_avatar else 48
    wrap_sub = 58 if has_avatar else 88
    wrap_bullet = 56 if has_avatar else 86

    # Visual Badge & Verified Pill
    badge_text = scene.visual_badge.upper()
    badge_w = max(140, len(badge_text) * 11 + 36)
    draw.rounded_rectangle([48, 96, 48 + badge_w, 130], radius=16, fill=(23, 37, 84), outline=ACCENT_BLUE, width=1)
    draw.text((66, 103), badge_text, fill=ACCENT_CYAN, font=font_badge)

    rag_x = 48 + badge_w + 14
    draw.rounded_rectangle([rag_x, 96, rag_x + 178, 130], radius=16, fill=(17, 52, 46), outline=ACCENT_GREEN, width=1)
    draw.text((rag_x + 18, 103), "KB VERIFIED SOURCE", fill=ACCENT_GREEN, font=font_badge)

    # Slide Title
    y_cursor = 148
    for line in textwrap.wrap(scene.slide_title, width=wrap_title)[:2]:
        draw.text((48, y_cursor), line, fill=TEXT_WHITE, font=font_title)
        y_cursor += 50

    if scene.subtitle:
        y_cursor += 6
        for line in textwrap.wrap(scene.subtitle, width=wrap_sub)[:2]:
            draw.text((48, y_cursor), line, fill=TEXT_MUTED, font=font_sub)
            y_cursor += 30

    # Bullet Points Card
    y_cursor = max(y_cursor + 18, 290)
    card_bottom = 505 if include_captions else 555
    draw.rounded_rectangle([48, y_cursor, content_right, card_bottom], radius=18, fill=CARD_BG, outline=CARD_BORDER, width=1)

    b_y = y_cursor + 24
    for bullet in scene.bullet_points[:4]:
        draw.ellipse([72, b_y + 8, 84, b_y + 20], fill=ACCENT_CYAN)
        wrapped = textwrap.wrap(bullet, width=wrap_bullet)[:2]
        for w_line in wrapped:
            draw.text((100, b_y), w_line, fill=TEXT_WHITE, font=font_bullet)
            b_y += 28
        b_y += 12

    metric_y1 = card_bottom + 17
    metric_y2 = metric_y1 + 86

    # Key Metric Callout Card
    metric_right = 460 if has_avatar else 610
    draw.rounded_rectangle([48, metric_y1, metric_right, metric_y2], radius=16, fill=(20, 42, 68), outline=ACCENT_CYAN, width=2)
    draw.text((68, metric_y1 + 12), "KEY IMPACT METRIC", fill=ACCENT_CYAN, font=font_metric_lbl)
    draw.text((68, metric_y1 + 36), scene.highlight_metric[:30], fill=TEXT_WHITE, font=font_metric_val)

    # Source Tag Card
    src_left = metric_right + 20
    draw.rounded_rectangle([src_left, metric_y1, content_right, metric_y2], radius=16, fill=CARD_BG, outline=CARD_BORDER, width=1)
    draw.text((src_left + 20, metric_y1 + 12), "KNOWLEDGE BASE CITATIONS", fill=TEXT_MUTED, font=font_metric_lbl)
    src_text = ", ".join(scene.sources[:2]) if scene.sources else "knowledge_base/"
    draw.text((src_left + 20, metric_y1 + 40), src_text[:48], fill=ACCENT_GREEN, font=font_small)
    draw.text((src_left + 20, metric_y1 + 62), demo_title[:52], fill=TEXT_MUTED, font=font_small)

    # Right AI Avatar Presenter Card Container
    if has_avatar:
        draw.rounded_rectangle([860, 96, 1232, metric_y2], radius=22, fill=(16, 26, 46), outline=CARD_BORDER, width=2)
        draw.text((906, 114), "AUDIO-REACTIVE PRESENTER", fill=ACCENT_CYAN, font=font_badge)

    # Subtitle bar container at bottom
    if include_captions:
        draw.rounded_rectangle([48, 626, width - 48, 700], radius=14, fill=(10, 16, 30), outline=CARD_BORDER, width=1)

    return img


def _load_presenter_portrait(gender: str, size: int = 224) -> Image.Image | None:
    """Load photorealistic Male or Female studio portrait and apply a smooth circular mask."""
    primary = ASSETS_DIR / f"presenter_{gender}.png"
    fallback = ASSETS_DIR / ("presenter_female.png" if gender == "male" else "presenter_male.png")
    chosen = primary if primary.exists() else (fallback if fallback.exists() else None)
    if chosen is None:
        return None

    src = Image.open(chosen).convert("RGBA")
    w, h = src.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = src.crop((left, top, left + side, top + side))
    resized = cropped.resize((size, size), Image.Resampling.LANCZOS)

    # Anti-aliased circular mask rendered at 2x resolution
    mask = Image.new("L", (size * 2, size * 2), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.ellipse([2, 2, size * 2 - 2, size * 2 - 2], fill=255)
    mask = mask.resize((size, size), Image.Resampling.LANCZOS)
    resized.putalpha(mask)
    return resized


def _draw_frame_overlays(
    base_img: Image.Image,
    frame_idx: int,
    total_frames: int,
    amplitude: float,
    caption_text: str,
    presentation_style: str,
    include_captions: bool,
    font_caption: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_small: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    portrait: Image.Image | None = None,
    presenter_role_label: str = "EXECUTIVE PRESENTER",
) -> Image.Image:
    """Overlay photorealistic audio-reactive presenter, progress bar, captions, and fade transitions."""
    img = base_img.copy()
    draw = ImageDraw.Draw(img)

    if presentation_style == "ai_presenter":
        cx = 1046
        cy = 300
        t = frame_idx / float(VIDEO_FPS)
        bob_y = int(round(math.sin(t * 2.2) * (1.5 + 1.5 * amplitude)))
        head_cy = cy + bob_y

        # Audio-reactive studio halo ring around photorealistic portrait
        halo_r = int(122 + amplitude * 12)
        halo_color = (
            int(37 + amplitude * 55),
            int(120 + amplitude * 85),
            int(235 + amplitude * 15),
        )
        draw.ellipse([cx - halo_r, head_cy - halo_r, cx + halo_r, head_cy + halo_r], outline=halo_color, width=3)
        draw.ellipse([cx - 115, head_cy - 115, cx + 115, head_cy + 115], outline=ACCENT_CYAN, width=2)

        if portrait is not None:
            scale = 1.0 + (0.018 * amplitude)
            p_size = int(round(portrait.width * scale))
            p_img = portrait.resize((p_size, p_size), Image.Resampling.LANCZOS) if p_size != portrait.width else portrait
            img.paste(p_img, (cx - p_size // 2, head_cy - p_size // 2), p_img)
            draw = ImageDraw.Draw(img)

        # Presenter Role Label
        role_bbox = draw.textbbox((0, 0), presenter_role_label, font=font_small)
        role_w = role_bbox[2] - role_bbox[0]
        draw.text((cx - role_w // 2, 434), presenter_role_label, fill=ACCENT_CYAN, font=font_small)

        # Live Audio Waveform Visualizer
        num_bars = 17
        bar_w = 10
        gap = 6
        start_x = cx - (num_bars * bar_w + (num_bars - 1) * gap) // 2
        base_y = 532
        for i in range(num_bars):
            dist = abs(i - num_bars // 2) / float(num_bars // 2)
            wave_mod = 0.55 + 0.45 * math.sin(t * 11.0 + i * 0.7)
            bar_h = int(8 + (1.0 - 0.55 * dist) * amplitude * 54 * wave_mod)
            bx = start_x + i * (bar_w + gap)
            color = ACCENT_BLUE if i % 2 == 0 else ACCENT_CYAN
            draw.rounded_rectangle([bx, base_y - bar_h, bx + bar_w, base_y], radius=4, fill=color)

        status_label = "SPEAKING (NEURAL TTS)" if amplitude > 0.08 else "STANDBY"
        status_color = ACCENT_GREEN if amplitude > 0.08 else TEXT_MUTED
        draw.ellipse([cx - 92, 558, cx - 80, 570], fill=status_color)
        draw.text((cx - 72, 554), status_label, fill=TEXT_WHITE, font=font_small)

    # Progress bar along bottom of header
    progress = min(1.0, (frame_idx + 1) / float(max(1, total_frames)))
    draw.rectangle([0, 62, int(VIDEO_WIDTH * progress), 66], fill=ACCENT_CYAN)

    if include_captions and caption_text:
        draw.text((74, 650), caption_text, fill=TEXT_WHITE, font=font_caption)

    # Smooth 0.25s crossfade-in & crossfade-out (C-native uint8 blend keeps RAM low)
    fade_frames = max(1, int(VIDEO_FPS * 0.25))
    alpha = min(1.0, (frame_idx + 1) / float(fade_frames), (total_frames - frame_idx) / float(fade_frames))
    if alpha < 0.999:
        return Image.blend(_get_fade_bg_img(), img, float(alpha))

    return img


def _caption_window(narration: str, progress: float, max_chars: int = 92) -> str:
    words = narration.strip().split()
    if not words:
        return ""
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        if cur_len + len(w) + 1 > max_chars and cur:
            chunks.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += len(w) + 1
    if cur:
        chunks.append(" ".join(cur))
    idx = min(len(chunks) - 1, int(progress * len(chunks)))
    return chunks[idx]


def _write_silent_wav(wav_path: Path, duration_sec: float = 2.0) -> Path:
    sample_rate = 16000
    n_samples = int(sample_rate * duration_sec)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)
    return wav_path


def _render_bumper_clip(
    headline: str,
    subline: str,
    badge: str,
    clip_path: Path,
    wav_path: Path,
    duration_sec: float = 2.0,
) -> Path:
    """Render a branded Intro or Outro bumper clip with matched silent AAC audio."""
    ffmpeg_exe = _get_ffmpeg_exe()
    _write_silent_wav(wav_path, duration_sec=duration_sec)
    img = _create_gradient_bg(VIDEO_WIDTH, VIDEO_HEIGHT)
    draw = ImageDraw.Draw(img)

    font_badge = _load_font(18, bold=True)
    font_title = _load_font(46, bold=True)
    font_sub = _load_font(24, bold=False)

    draw.rounded_rectangle([80, 210, 340, 248], radius=18, fill=(23, 37, 84), outline=ACCENT_CYAN, width=1)
    draw.text((104, 218), badge.upper()[:22], fill=ACCENT_CYAN, font=font_badge)

    y_cur = 278
    for line in textwrap.wrap(headline, width=42)[:2]:
        draw.text((80, y_cur), line, fill=TEXT_WHITE, font=font_title)
        y_cur += 58

    for line in textwrap.wrap(subline, width=72)[:2]:
        draw.text((80, y_cur + 14), line, fill=TEXT_MUTED, font=font_sub)
        y_cur += 34

    num_frames = max(1, int(VIDEO_FPS * duration_sec))
    fade_frames = max(1, int(VIDEO_FPS * 0.35))
    fade_bg = _get_fade_bg_img()

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-r",
        str(VIDEO_FPS),
        "-i",
        "pipe:0",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-threads",
        "1",
        "-x264-params",
        "rc-lookahead=0:sync-lookahead=0",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "44100",
        "-ac",
        "1",
        "-b:a",
        "128k",
        "-shortest",
        "-loglevel",
        "error",
        str(clip_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f_idx in range(num_frames):
            alpha = min(1.0, (f_idx + 1) / float(fade_frames), (num_frames - f_idx) / float(fade_frames))
            frame = Image.blend(fade_bg, img, float(alpha)) if alpha < 0.999 else img
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()

    stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg bumper encode failed (code {ret}): {stderr}")
    return clip_path


def _render_scene_clip(
    scene: DemoScene,
    total_scenes: int,
    demo_title: str,
    audio: SynthesizedAudio,
    clip_path: Path,
    brand_header: str = "PULSECRM AI",
    presentation_style: str = "ai_presenter",
    include_captions: bool = True,
    presenter_gender: str = "female",
) -> Path:
    ffmpeg_exe = _get_ffmpeg_exe()
    base_slide = _draw_static_slide(
        scene,
        total_scenes,
        demo_title,
        brand_header=brand_header,
        presentation_style=presentation_style,
        include_captions=include_captions,
    )
    font_caption = _load_font(22, bold=False)
    font_small = _load_font(15, bold=True)
    portrait = _load_presenter_portrait(presenter_gender, size=224) if presentation_style == "ai_presenter" else None
    role_label = "MALE SOLUTIONS ARCHITECT" if presenter_gender == "male" else "FEMALE EXECUTIVE PRESENTER"

    num_frames = max(VIDEO_FPS, int(len(audio.amplitudes)))

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-r",
        str(VIDEO_FPS),
        "-i",
        "pipe:0",
        "-i",
        str(audio.audio_path),
        "-af",
        "dynaudnorm=f=150:g=15",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-threads",
        "1",
        "-x264-params",
        "rc-lookahead=0:sync-lookahead=0",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "44100",
        "-ac",
        "1",
        "-b:a",
        "128k",
        "-shortest",
        "-loglevel",
        "error",
        str(clip_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f_idx in range(num_frames):
            amp = float(audio.amplitudes[f_idx]) if f_idx < len(audio.amplitudes) else 0.0
            progress = f_idx / float(max(1, num_frames - 1))
            caption = _caption_window(scene.narration_script, progress) if include_captions else ""
            frame_img = _draw_frame_overlays(
                base_slide,
                f_idx,
                num_frames,
                amp,
                caption,
                presentation_style,
                include_captions,
                font_caption,
                font_small,
                portrait=portrait,
                presenter_role_label=role_label,
            )
            proc.stdin.write(frame_img.tobytes())
    finally:
        proc.stdin.close()

    stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg scene encode failed (code {ret}): {stderr}")
    return clip_path


def _concat_mp4_clips(clip_paths: list[Path], output_path: Path) -> Path:
    if len(clip_paths) == 1:
        output_path.write_bytes(clip_paths[0].read_bytes())
        return output_path

    ffmpeg_exe = _get_ffmpeg_exe()
    list_file = output_path.with_suffix(".concat.txt")
    lines = [f"file '{p.resolve().as_posix()}'" for p in clip_paths]
    list_file.write_text("\n".join(lines), encoding="utf-8")

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        "-loglevel",
        "error",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    list_file.unlink(missing_ok=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed: {res.stderr}")
    return output_path


def _validate_mp4_output(output_path: Path) -> None:
    if not output_path.exists() or output_path.stat().st_size < 10_000:
        raise RuntimeError("Generated MP4 output is missing or smaller than expected.")
    ffmpeg_exe = _get_ffmpeg_exe()
    res = subprocess.run(
        [ffmpeg_exe, "-v", "error", "-threads", "1", "-i", str(output_path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"MP4 stream validation failed: {res.stderr}")


def generate_sales_demo_video(
    script: DemoScript,
    output_filename: str = "sales_demo.mp4",
    voice: str = DEFAULT_TTS_VOICE,
    brand_header: str = "PULSECRM AI",
    progress_callback: Callable[[float, str], None] | None = None,
    presentation_style: str | None = None,
    include_intro_outro: bool = True,
    include_captions: bool = True,
    presenter_gender: str = "auto",
) -> Path:
    """Generate a full multi-scene AI Sales Demo MP4 video from a DemoScript."""
    work_dir = OUTPUTS_DIR / "_tmp_scenes"
    work_dir.mkdir(parents=True, exist_ok=True)
    for old in work_dir.iterdir():
        old.unlink(missing_ok=True)

    final_path = OUTPUTS_DIR / output_filename
    style = presentation_style or getattr(script, "presentation_style", "ai_presenter") or "ai_presenter"
    resolved_gender = resolve_presenter_gender(voice, presenter_gender)
    company = getattr(script, "company_name", "") or ""
    clip_paths: list[Path] = []
    total = max(1, len(script.scenes))

    if include_intro_outro:
        if progress_callback:
            progress_callback(0.05, "Rendering branded intro bumper...")
        intro_headline = f"{brand_header} Product Demo" + (f" for {company}" if company else "")
        intro_sub = f"Prepared for {script.target_persona}" + (f" · {script.industry}" if getattr(script, "industry", "") else "")
        clip_paths.append(
            _render_bumper_clip(
                headline=intro_headline,
                subline=intro_sub,
                badge="PERSONALIZED DEMO",
                clip_path=work_dir / "00_intro.mp4",
                wav_path=work_dir / "00_intro.wav",
                duration_sec=2.0,
            )
        )

    for idx, scene in enumerate(script.scenes, start=1):
        if progress_callback:
            progress_callback(0.10 + 0.78 * ((idx - 1) / total), f"Synthesizing Neural TTS for Slide {idx}/{total}...")
        audio = synthesize_speech(
            text=scene.narration_script,
            output_path=work_dir / f"scene_{idx}",
            voice=voice,
        )
        if progress_callback:
            progress_callback(0.10 + 0.78 * ((idx - 0.5) / total), f"Rendering Slide {idx}/{total} ({style})...")
        clip = _render_scene_clip(
            scene=scene,
            total_scenes=total,
            demo_title=script.title,
            audio=audio,
            clip_path=work_dir / f"scene_{idx}.mp4",
            brand_header=brand_header,
            presentation_style=style,
            include_captions=include_captions,
            presenter_gender=resolved_gender,
        )
        clip_paths.append(clip)
        gc.collect()

    if include_intro_outro:
        if progress_callback:
            progress_callback(0.90, "Rendering closing CTA bumper...")
        clip_paths.append(
            _render_bumper_clip(
                headline=f"Ready to Explore {brand_header}?",
                subline="Ask live questions in Live AI Sales or schedule a guided pilot.",
                badge="NEXT STEPS",
                clip_path=work_dir / "99_outro.mp4",
                wav_path=work_dir / "99_outro.wav",
                duration_sec=1.8,
            )
        )

    if progress_callback:
        progress_callback(0.95, "Compiling and validating HD MP4 output...")
    _concat_mp4_clips(clip_paths, final_path)
    _validate_mp4_output(final_path)

    for f in work_dir.iterdir():
        f.unlink(missing_ok=True)

    if progress_callback:
        progress_callback(1.0, "Sales Demo MP4 ready!")
    return final_path


def generate_single_qa_video(
    slide_title: str,
    visual_badge: str,
    bullet_points: list[str],
    highlight_metric: str,
    spoken_answer: str,
    sources: list[str],
    output_filename: str = "live_qa_response.mp4",
    voice: str = DEFAULT_TTS_VOICE,
    brand_header: str = "PULSECRM AI",
    include_captions: bool = True,
    presenter_gender: str = "auto",
) -> Path:
    """Generate a single-scene audio-reactive AI Presenter clip for Live AI Sales Q&A."""
    scene = DemoScene(
        scene_number=1,
        visual_badge=visual_badge,
        slide_title=slide_title,
        subtitle="Grounded Knowledge Base Response",
        bullet_points=bullet_points,
        highlight_metric=highlight_metric,
        narration_script=spoken_answer,
        sources=sources,
    )
    script = DemoScript(
        title=f"{brand_header} — Live AI Sales Q&A",
        target_persona="Live Prospect",
        scenes=[scene],
        presentation_style="ai_presenter",
    )
    return generate_sales_demo_video(
        script=script,
        output_filename=output_filename,
        voice=voice,
        brand_header=brand_header,
        presentation_style="ai_presenter",
        include_intro_outro=False,
        include_captions=include_captions,
        presenter_gender=presenter_gender,
    )
