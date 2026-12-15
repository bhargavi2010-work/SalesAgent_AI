"""Neural Text-to-Speech (TTS) & Audio Feature Envelope Extractor.

Implements:
- Free Microsoft Neural TTS via `edge-tts` (async, with fast reachability check)
- Automatic Windows SAPI5 offline fallback if no network is available
- Real-time PCM audio decoding via `imageio-ffmpeg` to extract per-frame
  RMS amplitude and spectral-brightness envelopes for audio-reactive animation
"""

from __future__ import annotations

import asyncio
import math
import shutil
import socket
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from src.config import DEFAULT_TTS_VOICE, VIDEO_FPS


@dataclass
class SynthesizedAudio:
    """Result of TTS synthesis plus audio-reactive animation envelopes."""

    audio_path: Path
    duration_sec: float
    amplitudes: np.ndarray  # shape: (num_frames,), normalized 0.0..1.0
    engine: str
    brightness: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))


def _can_reach_edge_tts(timeout: float = 1.5) -> bool:
    """Quick socket check so offline environments fall back immediately instead of stalling."""
    try:
        with socket.create_connection(("speech.platform.bing.com", 443), timeout=timeout):
            return True
    except OSError:
        return False


async def _edge_tts_save(text: str, voice: str, output_path: Path) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice)
    await asyncio.wait_for(communicate.save(str(output_path)), timeout=15.0)


def _run_async(coro) -> None:
    """Safely run an async coroutine whether or not an event loop is active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda: asyncio.run(coro)).result()


def _fallback_windows_sapi_wav(text: str, wav_path: Path) -> bool:
    """Offline fallback on Windows using built-in .NET SpeechSynthesizer."""
    safe_text = text.replace("'", "''").replace("\n", " ")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = 1; "
        f"$s.SetOutputToWaveFile('{str(wav_path)}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose();"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        return res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 1000
    except Exception:
        return False


def _generate_synthetic_speech_wav(text: str, wav_path: Path) -> None:
    """Last-resort offline fallback: soft pleasant cadence tone matching text length."""
    sample_rate = 16000
    words = max(len(text.split()), 6)
    duration = max(3.0, min(14.0, words / 2.6))
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    envelope = 0.5 + 0.5 * np.sin(2 * math.pi * 3.2 * t)
    signal = (0.04 * envelope * np.sin(2 * math.pi * 220.0 * t)).astype(np.float32)
    pcm = (signal * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def extract_audio_features(audio_path: Path, fps: int = VIDEO_FPS) -> tuple[float, np.ndarray, np.ndarray]:
    """Decode audio into 16kHz mono PCM and extract per-frame RMS amplitude & zero-crossing brightness."""
    ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    sample_rate = 16000
    cmd = [
        ffmpeg_exe,
        "-i",
        str(audio_path),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-loglevel",
        "error",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        zeros = np.zeros(2 * fps, dtype=np.float32)
        return 2.0, zeros, zeros.copy()

    duration_sec = samples.size / float(sample_rate)
    num_frames = max(1, int(math.ceil(duration_sec * fps)))
    samples_per_frame = max(1, int(sample_rate / fps))

    amplitudes = np.zeros(num_frames, dtype=np.float32)
    brightness = np.zeros(num_frames, dtype=np.float32)
    for idx in range(num_frames):
        start = idx * samples_per_frame
        end = min(samples.size, start + samples_per_frame)
        if start < end:
            chunk = samples[start:end]
            amplitudes[idx] = float(np.sqrt(np.mean(chunk * chunk)))
            if chunk.size > 1:
                zcr = float(np.mean(np.abs(np.diff(np.signbit(chunk)))))
                brightness[idx] = zcr

    peak = float(np.percentile(amplitudes, 95)) if amplitudes.size > 0 else 1.0
    if peak > 1e-5:
        amplitudes = np.clip(amplitudes / peak, 0.0, 1.0)

    b_peak = float(np.percentile(brightness, 95)) if brightness.size > 0 else 1.0
    if b_peak > 1e-5:
        brightness = np.clip(brightness / b_peak, 0.0, 1.0)

    if amplitudes.size >= 3:
        kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
        amplitudes = np.convolve(amplitudes, kernel, mode="same")
        brightness = np.convolve(brightness, kernel, mode="same")

    return duration_sec, amplitudes, brightness


def extract_audio_envelope(audio_path: Path, fps: int = VIDEO_FPS) -> tuple[float, np.ndarray]:
    """Backward-compatible helper returning (duration_sec, amplitudes)."""
    duration_sec, amplitudes, _ = extract_audio_features(audio_path, fps=fps)
    return duration_sec, amplitudes


def synthesize_speech(
    text: str,
    output_path: Path,
    voice: str = DEFAULT_TTS_VOICE,
    fps: int = VIDEO_FPS,
) -> SynthesizedAudio:
    """Generate spoken audio using edge-tts (with automatic offline fallback) and return audio envelopes."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_text = " ".join(text.strip().split())
    if not clean_text:
        clean_text = "Welcome to your personalized AI Sales Demo."

    engine = "edge-tts"
    final_path = output_path.with_suffix(".mp3")

    used_edge = False
    if _can_reach_edge_tts():
        try:
            _run_async(_edge_tts_save(clean_text, voice, final_path))
            if final_path.exists() and final_path.stat().st_size >= 500:
                used_edge = True
        except Exception:
            used_edge = False

    if not used_edge:
        wav_path = output_path.with_suffix(".wav")
        if _fallback_windows_sapi_wav(clean_text, wav_path):
            final_path = wav_path
            engine = "windows-sapi5-offline"
        else:
            _generate_synthetic_speech_wav(clean_text, wav_path)
            final_path = wav_path
            engine = "synthetic-fallback"

    duration_sec, amplitudes, brightness = extract_audio_features(final_path, fps=fps)
    return SynthesizedAudio(
        audio_path=final_path,
        duration_sec=duration_sec,
        amplitudes=amplitudes,
        brightness=brightness,
        engine=engine,
    )
