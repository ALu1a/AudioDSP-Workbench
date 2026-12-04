"""信号合成与 WAV 音频读写模块（v0.1）。"""

import numpy as np
from scipy.io import wavfile


def generate_noisy_audio(
    fs: int = 8000,
    duration: float = 2.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """合成一段带高频啸叫和白噪声的音频信号。

    参数:
        fs: 采样率（Hz），即每秒采集多少个样点。
        duration: 音频时长（秒）。
        seed: 随机数种子，保证每次生成的噪声可复现。

    返回:
        (t, clean, noisy): 时间轴数组、纯净信号、带噪信号。
    """
    n_samples = int(fs * duration)
    # 离散时间轴 t[n] = n / fs
    t = np.arange(n_samples) / fs

    # 纯净目标信号：440 Hz（标准音 A4）+ 880 Hz（高八度 A5）
    clean = 0.6 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)

    # 干扰成分：2500 Hz 刺耳高频啸叫 + 微弱高斯白噪声
    rng = np.random.default_rng(seed)
    whine = 0.25 * np.sin(2 * np.pi * 2500 * t)
    white_noise = 0.05 * rng.normal(0.0, 1.0, size=n_samples)

    noisy = clean + whine + white_noise
    return t, clean, noisy


def save_wav(filepath: str, fs: int, signal: np.ndarray) -> None:
    """将浮点信号归一化并保存为 16 位 PCM 格式的 WAV 文件。"""
    peak = np.max(np.abs(signal))
    normalized = signal / peak if peak > 1.0 else signal
    pcm16 = np.int16(normalized * 32767)
    wavfile.write(filepath, fs, pcm16)