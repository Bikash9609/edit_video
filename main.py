from __future__ import annotations

import atexit
import os
import platform
import re
import signal
import shutil
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import questionary
from moviepy import (
    AudioFileClip,
    ImageClip,
    VideoFileClip,
)
import moviepy.video.fx as vfx
from pydub import AudioSegment
from pymusiclooper.analysis import find_best_loop_points
from pymusiclooper.audio import MLAudio
from rich.console import Console

console = Console()
IS_MACOS = platform.system() == "Darwin"
DEFAULT_FPS = 30
_WINDOWS_BEST_H264_CODEC: str | None = None
_WINDOWS_FFMPEG_ENCODERS_TEXT: str | None = None

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

BASE_DIR = Path(__file__).resolve().parent
INPUTS_DIR = BASE_DIR / "inputs"
MEDIA_DIR = BASE_DIR / "media_inputs"
OUTPUTS_DIR = BASE_DIR / "outputs"
TEMP_DIR = BASE_DIR / "temp"
_CLEANUP_DONE = False


def cleanup_temp_dir() -> None:
    global _CLEANUP_DONE
    if _CLEANUP_DONE or not TEMP_DIR.exists():
        return
    for path in TEMP_DIR.iterdir():
        try:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        except Exception:
            pass
    _CLEANUP_DONE = True


def register_cleanup_handlers() -> None:
    atexit.register(cleanup_temp_dir)

    def _handle_termination(signum, frame) -> None:
        cleanup_temp_dir()
        raise SystemExit(128 + int(signum))

    signal.signal(signal.SIGINT, _handle_termination)
    signal.signal(signal.SIGTERM, _handle_termination)


@dataclass
class RenderConfig:
    mode: str
    width: int | None = None
    height: int | None = None
    fps: int | None = None


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def parse_duration_to_ms(value: str) -> int:
    cleaned = value.strip().lower().replace(" ", "")
    parts = re.findall(r"(\d+)(h|m|s)", cleaned)
    if not parts:
        raise ValueError("Invalid duration format. Use 30m, 1h, 1h30m, etc.")

    total_seconds = 0
    consumed = ""
    for amount, unit in parts:
        consumed += f"{amount}{unit}"
        qty = int(amount)
        if unit == "h":
            total_seconds += qty * 3600
        elif unit == "m":
            total_seconds += qty * 60
        else:
            total_seconds += qty

    if consumed != cleaned or total_seconds <= 0:
        raise ValueError("Invalid duration format. Use 30m, 1h, 1h30m, etc.")

    return total_seconds * 1000


def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH. Install ffmpeg and re-run.")


def _get_ffmpeg_encoders_text() -> str:
    global _WINDOWS_FFMPEG_ENCODERS_TEXT
    if _WINDOWS_FFMPEG_ENCODERS_TEXT is not None:
        return _WINDOWS_FFMPEG_ENCODERS_TEXT
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        _WINDOWS_FFMPEG_ENCODERS_TEXT = proc.stdout or ""
    except Exception:
        _WINDOWS_FFMPEG_ENCODERS_TEXT = ""
    return _WINDOWS_FFMPEG_ENCODERS_TEXT


def choose_windows_best_h264_codec() -> str:
    global _WINDOWS_BEST_H264_CODEC
    if _WINDOWS_BEST_H264_CODEC is not None:
        return _WINDOWS_BEST_H264_CODEC

    # Prefer NVENC > AMF > QSV, then fall back to software x264.
    encoders_text = _get_ffmpeg_encoders_text()
    for candidate in ("h264_nvenc", "h264_amf", "h264_qsv"):
        if candidate in encoders_text:
            _WINDOWS_BEST_H264_CODEC = candidate
            return _WINDOWS_BEST_H264_CODEC

    _WINDOWS_BEST_H264_CODEC = "libx264"
    return _WINDOWS_BEST_H264_CODEC


def crossfade_ms(a: int, b: int, preferred: int = 2500) -> int:
    return max(50, min(preferred, a // 3, b // 3))


def append_with_crossfade(base: AudioSegment, incoming: AudioSegment, fade_ms: int) -> AudioSegment:
    if len(base) == 0:
        return incoming
    if len(incoming) == 0:
        return base
    safe_fade = crossfade_ms(len(base), len(incoming), preferred=fade_ms)
    return base.append(incoming, crossfade=safe_fade)


def repeat_to_target(segment: AudioSegment, target_ms: int) -> AudioSegment:
    if len(segment) <= 0:
        return segment
    repeats = (target_ms // len(segment)) + 1
    return (segment * repeats)[:target_ms]


def find_loop_window_ms(audio_path: Path) -> tuple[int, int] | None:
    try:
        mlaudio = MLAudio(str(audio_path))
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="divide by zero encountered in log10",
                category=RuntimeWarning,
            )
            loop_pairs = find_best_loop_points(mlaudio, min_duration_multiplier=0.2)
        if not loop_pairs:
            return None
        best = loop_pairs[0]
        loop_start_ms = int(mlaudio.samples_to_seconds(best.loop_start) * 1000)
        loop_end_ms = int(mlaudio.samples_to_seconds(best.loop_end) * 1000)
        if loop_end_ms - loop_start_ms < 1500:
            return None
        return loop_start_ms, loop_end_ms
    except Exception as exc:
        console.print(f"[yellow]Loop-point detection fallback for {audio_path.name}: {exc}[/yellow]")
        return None


def build_looped_audio(audio_path: Path, target_ms: int) -> AudioSegment:
    source = AudioSegment.from_file(audio_path)
    if len(source) >= target_ms:
        return source[:target_ms]

    detected = find_loop_window_ms(audio_path)
    if detected is None:
        return repeat_to_target(source, target_ms)

    loop_start_ms, loop_end_ms = detected
    intro = source[:loop_start_ms]
    loop_body = source[loop_start_ms:loop_end_ms]
    outro = source[loop_end_ms:]
    if len(loop_body) < 1000:
        return repeat_to_target(source, target_ms)

    target_before_outro = max(0, target_ms - len(outro))
    loop_needed = max(0, target_before_outro - len(intro))
    repeated_loop = repeat_to_target(loop_body, loop_needed) if loop_needed > 0 else AudioSegment.empty()
    out = intro + repeated_loop + outro
    return out[:target_ms]


def prompt_duration_ms() -> int:
    while True:
        value = questionary.text(
            "Target duration (examples: 30m, 1h, 1h30m):", default="1h"
        ).ask()
        if not value:
            continue
        try:
            return parse_duration_to_ms(value)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")


def prompt_render_config() -> RenderConfig:
    choice = questionary.select(
        "Video render mode:",
        choices=[
            "1080p30 preserve+pad",
            "1080p30 center-crop",
            "source-native",
            "custom",
        ],
    ).ask()

    if choice == "1080p30 preserve+pad":
        return RenderConfig(mode="preserve_pad", width=1920, height=1080, fps=30)
    if choice == "1080p30 center-crop":
        return RenderConfig(mode="center_crop", width=1920, height=1080, fps=30)
    if choice == "source-native":
        return RenderConfig(mode="source_native")

    width = int(questionary.text("Custom width:", default="1920").ask() or "1920")
    height = int(questionary.text("Custom height:", default="1080").ask() or "1080")
    fps = int(questionary.text("Custom fps:", default="30").ask() or "30")
    custom_mode = questionary.select(
        "Custom fit style:", choices=["preserve+pad", "center-crop"]
    ).ask()
    mode = "preserve_pad" if custom_mode == "preserve+pad" else "center_crop"
    return RenderConfig(mode=mode, width=width, height=height, fps=fps)


def resolve_media(audio_file: Path) -> Path | None:
    if not MEDIA_DIR.exists():
        return None
    key = normalize_name(audio_file.stem)
    matches: list[Path] = []
    for media in MEDIA_DIR.iterdir():
        if media.is_file() and normalize_name(media.stem) == key:
            matches.append(media)
    if not matches:
        return None
    matches.sort(key=lambda p: (p.suffix.lower() not in VIDEO_EXTS, p.name.lower()))
    return matches[0]


def apply_render_mode(clip, render: RenderConfig):
    if render.mode == "source_native":
        return clip
    if render.width is None or render.height is None:
        return clip

    if render.mode == "preserve_pad":
        resized = clip.resized(new_size=(render.width, render.height))
        return resized.with_background_color(
            size=(render.width, render.height),
            color=(0, 0, 0),
            pos=("center", "center"),
        )

    ratio = max(render.width / clip.w, render.height / clip.h)
    resized = clip.resized(new_size=(int(clip.w * ratio), int(clip.h * ratio)))
    return resized.cropped(
        x_center=resized.w / 2,
        y_center=resized.h / 2,
        width=render.width,
        height=render.height,
    )


def build_visual_clip(media_path: Path, target_seconds: float, render: RenderConfig):
    suffix = media_path.suffix.lower()
    if suffix in IMAGE_EXTS:
        clip = ImageClip(str(media_path)).with_duration(target_seconds)
        clip = clip.with_fps(render.fps or DEFAULT_FPS)
        return apply_render_mode(clip, render)

    if suffix in VIDEO_EXTS:
        src = VideoFileClip(str(media_path)).without_audio()
        if src.duration <= 0:
            raise RuntimeError(f"Invalid video duration for {media_path.name}")
        # MoviePy v2 uses with_effects instead of fx.
        looped = src.with_effects([vfx.Loop(duration=target_seconds)])
        if render.fps:
            looped = looped.with_fps(render.fps)
        return apply_render_mode(looped, render)

    raise RuntimeError(f"Unsupported media extension: {media_path.suffix}")


def export_media_output(
    looped_audio: AudioSegment,
    media_path: Path,
    audio_name: str,
    timestamp: str,
    target_ms: int,
    render: RenderConfig,
) -> Path:
    target_seconds = target_ms / 1000.0
    output_path = OUTPUTS_DIR / f"{audio_name}_output_{timestamp}.mp4"
    worker_threads = max(1, min(4, (os.cpu_count() or 2) // 2))

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False, dir=TEMP_DIR) as tmp:
        temp_audio_path = Path(tmp.name)

    looped_audio.export(str(temp_audio_path), format="mp3", bitrate="320k")
    visual_clip = build_visual_clip(media_path, target_seconds, render)
    audio_clip = AudioFileClip(str(temp_audio_path)).subclipped(0, target_seconds)
    final_clip = visual_clip.with_audio(audio_clip)
    if IS_MACOS:
        codec = "h264_videotoolbox"
        ffmpeg_params = ["-allow_sw", "1"]
    else:
        codec = choose_windows_best_h264_codec()
        # `libx264` is software; make it faster when we don't have HW encoders.
        ffmpeg_params = ["-preset", "veryfast"] if codec == "libx264" else None
    output_fps = render.fps or getattr(final_clip, "fps", None) or DEFAULT_FPS
    final_clip.write_videofile(
        str(output_path),
        codec=codec,
        audio_codec="aac",
        bitrate="12M",
        audio_bitrate="320k",
        fps=output_fps,
        threads=worker_threads,
        ffmpeg_params=ffmpeg_params,
        temp_audiofile_path=str(TEMP_DIR),
    )
    final_clip.close()
    visual_clip.close()
    audio_clip.close()
    temp_audio_path.unlink(missing_ok=True)
    return output_path


def export_audio_output(looped_audio: AudioSegment, audio_name: str, timestamp: str) -> Path:
    output_path = OUTPUTS_DIR / f"{audio_name}_output_{timestamp}.mp3"
    looped_audio.export(str(output_path), format="mp3", bitrate="320k")
    return output_path


def process_one_track(
    audio_file: Path,
    target_ms: int,
    render: RenderConfig,
    index: int,
    total: int,
) -> tuple[bool, str]:
    pct = int((index / total) * 100)
    console.print(f"[cyan]{pct}%[/cyan] [{index}/{total}] Processing [bold]{audio_file.name}[/bold]")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    media_path = resolve_media(audio_file)

    console.print("  - Step 1/4: Building looped audio...")
    looped_audio = build_looped_audio(audio_file, target_ms)

    if media_path is None:
        console.print("  - Step 2/4: No matching media found. Exporting MP3...")
        out = export_audio_output(looped_audio, audio_file.stem, timestamp)
        console.print(f"  - Step 3/4: Done -> {out.name}")
        return True, f"{audio_file.name} -> {out.name}"

    console.print(f"  - Step 2/4: Media matched -> {media_path.name}")
    console.print("  - Step 3/4: Building visual loop + muxing MP4...")
    out = export_media_output(
        looped_audio=looped_audio,
        media_path=media_path,
        audio_name=audio_file.stem,
        timestamp=timestamp,
        target_ms=target_ms,
        render=render,
    )
    console.print(f"  - Step 4/4: Done -> {out.name}")
    return True, f"{audio_file.name} -> {out.name}"


def main() -> None:
    ensure_ffmpeg()
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    register_cleanup_handlers()

    audio_files = sorted(
        [p for p in INPUTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS]
    )
    if not audio_files:
        console.print(f"[red]No input audio found in {INPUTS_DIR}[/red]")
        return

    console.print(f"[green]Found {len(audio_files)} audio file(s).[/green]")
    target_ms = prompt_duration_ms()
    render = prompt_render_config()
    console.print(f"[green]Target duration: {target_ms / 1000:.1f}s[/green]")

    succeeded = 0
    failed = 0
    for idx, audio_file in enumerate(audio_files, start=1):
        try:
            ok, message = process_one_track(
                audio_file=audio_file,
                target_ms=target_ms,
                render=render,
                index=idx,
                total=len(audio_files),
            )
            if ok:
                succeeded += 1
                console.print(f"[green]SUCCESS[/green] {message}")
        except Exception as exc:
            failed += 1
            console.print(f"[red]FAILED[/red] {audio_file.name}: {exc}")

    console.print("")
    console.print(
        f"[bold]Batch completed[/bold] | total={len(audio_files)} success={succeeded} failed={failed}"
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup_temp_dir()
