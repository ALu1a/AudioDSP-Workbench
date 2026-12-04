"""v0.1 快速演示：合成带噪音频、绘制频谱并验证奈奎斯特混叠。"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# 确保直接运行脚本时能导入根目录下的 src 模块
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.signals import generate_noisy_audio, save_wav
from src.spectrum import compute_single_sided_spectrum


def main() -> None:
    fs = 8000
    t, clean, noisy = generate_noisy_audio(fs=fs, duration=2.0)

    # 1. 保存音频文件，方便用播放器直接对比听感
    os.makedirs("output", exist_ok=True)
    save_wav("output/v01_clean.wav", fs, clean)
    save_wav("output/v01_noisy.wav", fs, noisy)
    print("已生成音频：output/v01_clean.wav 和 output/v01_noisy.wav")

    # 2. 计算带噪信号的频谱
    freqs, amps = compute_single_sided_spectrum(noisy, fs)

    # 3. 混叠实验：用 3000 Hz 的过低采样率去采一个 2500 Hz 的纯正弦波
    fs_low = 3000
    t_low = np.arange(int(fs_low * 1.0)) / fs_low
    alias_sig = np.sin(2 * np.pi * 2500 * t_low)
    f_low, a_low = compute_single_sided_spectrum(alias_sig, fs_low)
    fake_freq = f_low[np.argmax(a_low)]
    print(f"混叠验证：2500 Hz 信号在 {fs_low} Hz 采样下，频谱中伪装成了 {fake_freq:.1f} Hz")

    # 4. 绘制三联图（使用英文标签避免 Windows 缺少中文字体导致方块乱码）
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)

    # 子图 1：截取前 20 毫秒观察时域波形
    mask = t <= 0.02
    axes[0].plot(t[mask] * 1000, clean[mask], label="Clean (440 + 880 Hz)", linewidth=1.5)
    axes[0].plot(t[mask] * 1000, noisy[mask], label="Noisy (+ 2500 Hz whine)", alpha=0.7)
    axes[0].set_title("Time Domain Waveform (First 20 ms)")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 子图 2：单边幅度谱
    axes[1].plot(freqs, amps, color="#d62728")
    axes[1].set_title("Single-Sided Amplitude Spectrum (fs = 8000 Hz)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Amplitude")
    axes[1].set_xlim(0, 4000)
    axes[1].grid(True, alpha=0.3)

    # 子图 3：频谱混叠现象
    axes[2].plot(f_low, a_low, color="#9467bd")
    axes[2].set_title(f"Aliasing Demo: 2500 Hz Sampled at {fs_low} Hz -> Appears at {fake_freq:.0f} Hz")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Amplitude")
    axes[2].set_xlim(0, fs_low / 2)
    axes[2].grid(True, alpha=0.3)

    plt.show()


if __name__ == "__main__":
    main()