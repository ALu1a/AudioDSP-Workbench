"""数字滤波器设计与应用模块（v0.2）"""

import numpy as np
from scipy.signal import butter, lfilter

def design_fir_lowpass(
    cutoff: float,
    fs: int,
    numtaps:  int = 61,
) -> np.ndarray:

    if numtaps < 3 or numtaps % 2 == 0:
        raise ValueError("numtaps 必须是大于等于 3 的奇数")
    if not (0 < cutoff < fs / 2):
        raise ValueError("cutoff 必须严格在 0 和 fs/2 之间")

    n = np.arange(numtaps, dtype=np.float64)

    alpha = (numtaps -1) /  2.0
    fn = cutoff /fs

    h_ideal = 2.0 * fn * np.sinc(2.0 *fn * (n - alpha))

    window = 0.54 -0.46 * np.cos(2.0 *np.pi * n / (numtaps - 1))
    h = h_ideal * window

    h = h / np.sum(h)
    return h


def design_iir_butterworth(
    cutoff: float,
    fs: int,
    order: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    if order < 1:
        raise ValueError("order 必须是大于等于 1 的整数")
    if not (0 < cutoff < fs / 2):
        raise ValueError("cutoff 必须严格在 0 和 fs / 2 之间")

    b, a = butter(order, cutoff, btype="low", fs=fs)
    return b, a


def apply_filter(
    signal: np.ndarray,
    b: np.ndarray,
    a: np.ndarray | None = None,
) -> np.ndarray:
    if a is None:
        a = np.array([1.0], dtype=np.float64)
    return lfilter(b, a, signal)
    