"""Phase-max RMSE: the error in the 5% bin of the gait cycle where it is largest."""

from typing import Optional, Sequence, Tuple

import numpy as np

N_POINTS = 101      # samples per time-normalized stride
N_BINS = 20         # 5% bins


def resample_stride(time: np.ndarray, series: np.ndarray, start: float, end: float) -> Optional[np.ndarray]:
    """Resample the frames between start and end to N_POINTS points. None if fewer than two frames."""
    mask = (time >= start) & (time <= end)
    if np.count_nonzero(mask) < 2:
        return None
    t = time[mask]
    return np.interp(np.linspace(0.0, 1.0, N_POINTS), (t - t[0]) / (t[-1] - t[0]), series[mask])


def phase_max_rmse(error: np.ndarray, time: np.ndarray, strides: Sequence[Tuple[float, float]]
                   ) -> Tuple[float, float, int]:
    """RMSE in the 5% bin of the gait cycle with the largest error, averaged over strides.

    Returns the RMSE, the bin centre in percent of the cycle and the number of strides.
    """
    cycles = [c for c in (resample_stride(time, error, t0, t1) for t0, t1 in strides) if c is not None]
    if not cycles:
        raise ValueError('no stride covers at least two frames')
    cycles = np.array(cycles)
    bin_of_point = np.clip(np.floor(np.linspace(0, 100, N_POINTS) / 5.0).astype(int), 0, N_BINS - 1)
    rmse = np.stack([np.sqrt(np.mean(cycles[:, bin_of_point == b] ** 2, axis=1)) for b in range(N_BINS)], axis=1)
    worst = int(np.argmax(rmse.mean(axis=0)))
    return float(rmse[:, worst].mean()), worst * 5.0 + 2.5, len(cycles)
