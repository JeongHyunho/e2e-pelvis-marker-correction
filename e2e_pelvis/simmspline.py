"""OpenSim's SimmSpline, the cubic spline of coordinate-driven joint translations (the knee in these models).

Coefficients are computed as in OpenSim's SimmSpline.cpp; outside the knots the spline is extended linearly.
"""

from typing import Tuple

import numpy as np
import torch


class SimmSpline:
    """Spline coefficients of increasing knots x and values y, computed in float64."""

    TINY_NUMBER = 1e-10

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.n = len(x)

        if self.n < 2:
            raise ValueError('SimmSpline requires at least 2 points')
        if len(self.y) != self.n:
            raise ValueError(f'SimmSpline with {self.n} x and {len(self.y)} y values')

        self.b, self.c, self.d = self._coefficients()

    def _coefficients(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Coefficients of S(x) = y[k] + b[k] dx + c[k] dx^2 + d[k] dx^3 on segment k, dx = x - x[k].

        Port of SimmSpline.cpp: a tridiagonal system with third-derivative end conditions, solved by elimination.
        """
        n = self.n
        x = self.x
        y = self.y
        TINY = self.TINY_NUMBER

        # Working arrays named as in SimmSpline.cpp
        _b = np.zeros(n, dtype=np.float64)
        _c = np.zeros(n, dtype=np.float64)
        _d = np.zeros(n, dtype=np.float64)

        if n == 2:
            t = max(TINY, x[1] - x[0])
            _b[0] = _b[1] = (y[1] - y[0]) / t
            return _b, _c, _d

        nm1 = n - 1
        nm2 = n - 2

        # Tridiagonal system: _b = diagonal, _d = off-diagonal, _c = right-hand side
        _d[0] = max(TINY, x[1] - x[0])
        _c[1] = (y[1] - y[0]) / _d[0]
        for i in range(1, nm1):
            _d[i] = max(TINY, x[i + 1] - x[i])
            _b[i] = 2.0 * (_d[i - 1] + _d[i])
            _c[i + 1] = (y[i + 1] - y[i]) / _d[i]
            _c[i] = _c[i + 1] - _c[i]

        # End conditions: third derivatives from divided differences
        _b[0] = -_d[0]
        _b[nm1] = -_d[nm2]
        _c[0] = 0.0
        _c[nm1] = 0.0

        if n > 3:
            d31 = max(TINY, x[3] - x[1])
            d20 = max(TINY, x[2] - x[0])
            d1 = max(TINY, x[nm1] - x[n - 3])
            d2 = max(TINY, x[nm2] - x[n - 4])
            d30 = max(TINY, x[3] - x[0])
            d3 = max(TINY, x[nm1] - x[n - 4])
            _c[0] = _c[2] / d31 - _c[1] / d20
            _c[nm1] = _c[nm2] / d1 - _c[n - 3] / d2
            _c[0] = _c[0] * _d[0] * _d[0] / d30
            _c[nm1] = -_c[nm1] * _d[nm2] * _d[nm2] / d3

        # Forward elimination
        for i in range(1, n):
            t = _d[i - 1] / _b[i - 1]
            _b[i] -= t * _d[i - 1]
            _c[i] -= t * _c[i - 1]

        # Back substitution
        _c[nm1] /= _b[nm1]
        for j in range(nm1):
            i = nm2 - j
            _c[i] = (_c[i] - _d[i] * _c[i + 1]) / _b[i]

        # Polynomial coefficients
        _b[nm1] = (y[nm1] - y[nm2]) / _d[nm2] + _d[nm2] * (_c[nm2] + 2.0 * _c[nm1])
        for i in range(nm1):
            _b[i] = (y[i + 1] - y[i]) / _d[i] - _d[i] * (_c[i + 1] + 2.0 * _c[i])
            _d[i] = (_c[i + 1] - _c[i]) / _d[i]
            _c[i] *= 3.0
        _c[nm1] *= 3.0
        _d[nm1] = _d[nm2]

        return _b, _c, _d

    def to_torch(self) -> 'SimmSplineTorch':
        return SimmSplineTorch(self.x, self.y, self.b, self.c, self.d)


class SimmSplineTorch:
    """Differentiable evaluation of a SimmSpline at tensors of any shape, with float32 knots and coefficients.

    The coefficient tensors stay on the CPU and are copied to the device and dtype of each input.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.b = torch.tensor(b, dtype=torch.float32)
        self.c = torch.tensor(c, dtype=torch.float32)
        self.d = torch.tensor(d, dtype=torch.float32)
        self.n = len(x)

    def __call__(self, x_eval: torch.Tensor) -> torch.Tensor:
        original_shape = x_eval.shape
        x_flat = x_eval.reshape(-1)

        device = x_eval.device
        dtype = x_eval.dtype
        x_knots = self.x.to(device=device, dtype=dtype)
        y_knots = self.y.to(device=device, dtype=dtype)
        b = self.b.to(device=device, dtype=dtype)
        c = self.c.to(device=device, dtype=dtype)
        d = self.d.to(device=device, dtype=dtype)

        n = self.n
        result = torch.zeros_like(x_flat)

        # Linear extrapolation below and above the knots
        below = x_flat < x_knots[0]
        if below.any():
            result[below] = y_knots[0] + (x_flat[below] - x_knots[0]) * b[0]

        above = x_flat > x_knots[n - 1]
        if above.any():
            result[above] = y_knots[n - 1] + (x_flat[above] - x_knots[n - 1]) * b[n - 1]

        in_range = ~below & ~above
        if in_range.any():
            x_in = x_flat[in_range]

            # Segment index k with x_knots[k] <= x < x_knots[k + 1]; the last segment at the last knot
            k = torch.searchsorted(x_knots, x_in, right=True) - 1
            k = torch.clamp(k, 0, n - 2)

            dx = x_in - x_knots[k]
            y_interp = y_knots[k] + dx * (b[k] + dx * (c[k] + dx * d[k]))
            result[in_range] = y_interp

        return result.reshape(original_shape)

    def derivative(self, x_eval: torch.Tensor, order: int = 1) -> torch.Tensor:
        """First (order 1) or second (order 2) derivative at x_eval."""
        if order not in (1, 2):
            raise ValueError('order must be 1 or 2')
        original_shape = x_eval.shape
        x_flat = x_eval.reshape(-1)

        device = x_eval.device
        dtype = x_eval.dtype
        x_knots = self.x.to(device=device, dtype=dtype)
        b = self.b.to(device=device, dtype=dtype)
        c = self.c.to(device=device, dtype=dtype)
        d = self.d.to(device=device, dtype=dtype)

        n = self.n
        result = torch.zeros_like(x_flat)

        below = x_flat < x_knots[0]
        above = x_flat > x_knots[n - 1]
        in_range = ~below & ~above

        # Outside the knots the spline is linear: constant slope, zero second derivative
        if order == 1:
            if below.any():
                result[below] = b[0]
            if above.any():
                result[above] = b[n - 1]

        if in_range.any():
            x_in = x_flat[in_range]
            k = torch.searchsorted(x_knots, x_in, right=True) - 1
            k = torch.clamp(k, 0, n - 2)
            dx = x_in - x_knots[k]

            if order == 1:
                deriv = b[k] + 2.0 * c[k] * dx + 3.0 * d[k] * dx ** 2
            else:
                deriv = 2.0 * c[k] + 6.0 * d[k] * dx

            result[in_range] = deriv

        return result.reshape(original_shape)
