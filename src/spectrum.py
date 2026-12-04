"""频谱分析模块（v0.1）。"""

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
    # rfft 专门针对实数信号，只计算 0 到 fs/2 的非负频率部分
    fft_vals = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    # 幅值归一化：先除以总点数 N，再把除直流和奈奎斯特频点外的能量乘以 2
    amplitudes = np.abs(fft_vals) / n
    if n % 2 == 0:
        amplitudes[1:-1] *= 2.0
    else:
        amplitudes[1:] *= 2.0

    return freqs, amplitudes