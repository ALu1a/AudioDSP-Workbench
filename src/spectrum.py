"""频谱分析模块（v0.1）"""

import numpy as np


def compute_single_sided_spectrum(
    signal: np.ndarray,
    fs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """计算实数信号的单边幅度谱。

    参数:
        signal: 一维实数时域信号数组。
        fs: 采样率（Hz）。

    返回:
        (freqs, amplitudes): 频率轴（0 到 fs/2）与对应的物理振幅。
    """
    n = len(signal)
    fft_vals = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    amplitudes = np.abs(fft_vals) / n
    if n % 2 == 0:
        amplitudes[1:-1] *= 2.0
    else:
        amplitudes[1:] *= 2.0

    return freqs, amplitudes