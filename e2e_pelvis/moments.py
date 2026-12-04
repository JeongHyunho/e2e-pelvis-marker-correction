"""Joint moments from coordinates: finite differences, inverse dynamics and a 6 Hz low-pass filter."""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .inverse_dynamics import InverseDynamics


def _butterworth3_forward_backward(x: np.ndarray, dt: float, cutoff_hz: float) -> np.ndarray:
    """OpenSim's low-pass (Signal::LowpassIIR): a 3rd-order Butterworth filter run forward, then backward."""
    wa = np.tan(2.0 * np.pi * cutoff_hz * dt / 2.0)
    wa2, wa3 = wa * wa, wa * wa * wa
    denom = (wa + 1.0) * (wa2 + wa + 1.0)
    a = np.array([wa3, 3.0 * wa3, 3.0 * wa3, wa3]) / denom
    b = np.array([3.0 * wa3 + 2.0 * wa2 - 2.0 * wa - 3.0,
                  3.0 * wa3 - 2.0 * wa2 - 2.0 * wa + 3.0,
                  (wa - 1.0) * (wa2 - wa + 1.0)]) / denom

    def one_pass(sig: np.ndarray) -> np.ndarray:
        out = np.empty_like(sig)
        out[:4] = sig[:4]
        for i in range(3, len(sig)):
            out[i] = (a[0] * sig[i] + a[1] * sig[i - 1] + a[2] * sig[i - 2] + a[3] * sig[i - 3]
                      - b[0] * out[i - 1] - b[1] * out[i - 2] - b[2] * out[i - 3])
        return out

    return one_pass(one_pass(np.asarray(x, dtype=np.float64))[::-1].copy())[::-1]


def lowpass_kernel(cutoff_hz: float, dt: float, tol: float = 1e-4) -> torch.Tensor:
    """FIR version of OpenSim's low-pass filter: its impulse response, truncated at tol of the peak."""
    n = int(round(10.0 / (cutoff_hz * dt))) + 50
    impulse = np.zeros(2 * n + 1)
    impulse[n] = 1.0
    h = _butterworth3_forward_backward(impulse, dt, cutoff_hz)
    k = next(k for k in range(1, n) if np.abs(h[n + k + 1:]).max() < tol * abs(h[n]))
    kernel = h[n - k:n + k + 1]
    return torch.tensor(kernel / kernel.sum(), dtype=torch.float32)


class JointMoments(nn.Module):
    """Generalized forces of a coordinate sequence sampled every dt seconds.

    The filter pads the sequence by repeating its end values, so the first and last margin frames are not reliable.
    """

    def __init__(self, solver: InverseDynamics, dt: float = 0.01, cutoff_hz: float = 6.0):
        super().__init__()
        self.solver = solver
        self.dt = dt
        kernel = lowpass_kernel(cutoff_hz, dt)
        self.register_buffer('kernel', kernel.reshape(1, 1, -1))
        self.half_width = (kernel.numel() - 1) // 2
        self.margin = self.half_width + 1

    def _velocity(self, q: torch.Tensor) -> torch.Tensor:
        qd = torch.zeros_like(q)
        qd[:, 1:-1] = (q[:, 2:] - q[:, :-2]) / (2 * self.dt)
        qd[:, 0] = (q[:, 1] - q[:, 0]) / self.dt
        qd[:, -1] = (q[:, -1] - q[:, -2]) / self.dt
        return qd

    def _acceleration(self, q: torch.Tensor) -> torch.Tensor:
        qdd = torch.zeros_like(q)
        dt2 = self.dt ** 2
        qdd[:, 1:-1] = (q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]) / dt2
        qdd[:, 0] = (q[:, 2] - 2 * q[:, 1] + q[:, 0]) / dt2
        qdd[:, -1] = (q[:, -1] - 2 * q[:, -2] + q[:, -3]) / dt2
        return qdd

    def _lowpass(self, tau: torch.Tensor) -> torch.Tensor:
        B, T, C = tau.shape
        x = tau.permute(0, 2, 1).reshape(B * C, 1, T)
        x = F.pad(x, (self.half_width, self.half_width), mode='replicate')
        return F.conv1d(x, self.kernel.to(dtype=x.dtype)).reshape(B, C, T).permute(0, 2, 1)

    def forward(self, q: torch.Tensor, grf_right: Optional[torch.Tensor] = None,
                grf_left: Optional[torch.Tensor] = None, cop_right: Optional[torch.Tensor] = None,
                cop_left: Optional[torch.Tensor] = None) -> torch.Tensor:
        """q: (B, T, C). grf_*: (B, T, 6) force and free moment, applied at cop_*: (B, T, 3), in the lab frame."""
        tau = self.solver.solve(q, self._velocity(q), self._acceleration(q),
                                grf_right, grf_left, cop_right, cop_left)
        return self._lowpass(tau)
