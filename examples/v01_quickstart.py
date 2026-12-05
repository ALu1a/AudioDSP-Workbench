"""v0.1 快速演示：合成带噪音频、绘制频谱并验证奈奎斯特混叠"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.signals import generate_noisy_audio, save_wav
from src.spectrum import compute_single_sided_spectrum


def main() -> None:
    fs = 8000
    t, clean, noisy = generate_noisy_audio(fs=fs, duration=2.0)

    os.makedirs("output", exist_ok=True)
    save_wav("output/v01_clean.wav", fs, clean)
    save_wav("output/v01_noisy.wav", fs, noisy)
    print("已生成音频：output/v01_clean.wav 和 output/v01_noisy.wav")

    freqs, amps = compute_single_sided_spectrum(noisy, fs)

    fs_low = 3000
    t_low = np.arange(int(fs_low * 1.0)) / fs_low
    alias_sig = np.sin(2 * np.pi * 2500 * t_low)
    f_low, a_low = compute_single_sided_spectrum(alias_sig, fs_low)
    fake_freq = f_low[np.argmax(a_low)]
    print(f"混叠验证：2500 Hz 信号在 {fs_low} Hz 采样下，频谱中伪装成了 {fake_freq:.1f} Hz")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)

    mask = t <= 0.02
    axes[0].plot(t[mask] * 1000, clean[mask], label="Clean (440 + 880 Hz)", linewidth=1.5)
    axes[0].plot(t[mask] * 1000, noisy[mask], label="Noisy (+ 2500 Hz whine)", alpha=0.7)
    axes[0].set_title("Time Domain Waveform (First 20 ms)")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(freqs, amps, color="#d62728")
    axes[1].set_title("Single-Sided Amplitude Spectrum (fs = 8000 Hz)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Amplitude")
    axes[1].set_xlim(0, 4000)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(f_low, a_low, color="#9467bd")
    axes[2].set_title(f"Aliasing Demo: 2500 Hz Sampled at {fs_low} Hz -> Appears at {fake_freq:.0f} Hz")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Amplitude")
    axes[2].set_xlim(0, fs_low / 2)
    axes[2].grid(True, alpha=0.3)

    plt.show()


if __name__ == "__main__":
    main()