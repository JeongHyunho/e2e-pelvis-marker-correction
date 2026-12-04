"""Differentiable inverse kinematics: weighted marker least squares solved per frame by adaptive Levenberg-Marquardt,
with gradients to the marker positions by the implicit function theorem."""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .fk import ForwardKinematics


class InverseKinematics(nn.Module):
    """Coordinates q that minimize sum_m w_m ||FK(q)_m - x_m||^2 for target markers x, frame by frame.

    Each frame takes damped Gauss-Newton (Levenberg-Marquardt) steps with its own damping factor, which starts at
    damping: an accepted step divides it by 3, a rejected one multiplies it by 10 (within 1e-7 to 1e6). A frame stops
    when its cost falls below tol, its largest step component below 1e-8, its step is not finite, or after three
    rejected steps in a row; all frames stop after max_iters iterations. The result is clamped to the coordinate
    ranges of the model.
    """

    def __init__(self, fk: ForwardKinematics, marker_weights: torch.Tensor, max_iters: int = 50, tol: float = 1e-6,
                 damping: float = 1e-3):
        super().__init__()
        self.fk = fk
        self.max_iters = max_iters
        self.tol = tol
        self.damping = damping

        self.register_buffer('marker_weights', marker_weights.float())
        self._register_coord_bounds()

    def _register_coord_bounds(self):
        num_coords = self.fk.num_coords
        lower = torch.full((num_coords,), -float('inf'))
        upper = torch.full((num_coords,), float('inf'))

        for joint in self.fk.chain.joints.values():
            for coord_name, (lo, hi) in zip(joint.coord_names, joint.coord_limits):
                idx = self.fk.chain.coord_index[coord_name]
                lower[idx] = lo
                upper[idx] = hi

        self.register_buffer('_coord_lower', lower)
        self.register_buffer('_coord_upper', upper)

    @classmethod
    def from_osim(cls, osim_path: str, marker_names: List[str], marker_weights: List[float], max_iters: int = 50
                  ) -> 'InverseKinematics':
        """IK of the markers marker_names of a model, with one weight per marker."""
        fk = ForwardKinematics.from_osim(osim_path, marker_names)
        weights = torch.tensor(marker_weights, dtype=torch.float32)
        return cls(fk, marker_weights=weights, max_iters=max_iters)

    @property
    def num_coords(self) -> int:
        return self.fk.num_coords

    def solve(self, markers_target: torch.Tensor, q_init: torch.Tensor, locked_coords: Optional[List[str]] = None,
              requires_grad: bool = True) -> Tuple[torch.Tensor, Dict]:
        """Coordinates (B, T, C) that fit markers_target (B, T, M, 3), starting from q_init.

        Coordinates named in locked_coords keep their initial values. With requires_grad the result carries gradients
        to markers_target (ImplicitIKFunction); without, it is detached. info holds the number of 'iterations' and
        'frac_converged', the fraction of frames that stopped before the last iteration.
        """
        B, T, M, _ = markers_target.shape
        device = markers_target.device
        dtype = markers_target.dtype

        free_mask = torch.ones(self.num_coords, dtype=torch.bool, device=device)
        if locked_coords:
            for coord in locked_coords:
                free_mask[self.fk.chain.coord_index[coord]] = False

        num_free = free_mask.sum().item()
        free_indices = torch.where(free_mask)[0]

        q = q_init.clone()

        # The iterations are not differentiated; the gradient comes from ImplicitIKFunction below
        markers_flat = markers_target.detach().reshape(B, T, -1)
        weights_sqrt = torch.sqrt(self.marker_weights).repeat_interleave(3)

        lam = torch.full((B, T), self.damping, device=device, dtype=dtype)
        converged_mask = torch.zeros(B, T, device=device, dtype=torch.bool)
        consecutive_rejects = torch.zeros(B, T, device=device, dtype=torch.long)
        markers_pred = None

        for iteration in range(self.max_iters):
            if markers_pred is None:
                markers_pred = self.fk(q.detach())
            markers_pred_flat = markers_pred.reshape(B, T, -1)

            r = (markers_pred_flat - markers_flat) * weights_sqrt
            cost_per_sample = (r ** 2).sum(dim=-1)

            converged_mask = converged_mask | (cost_per_sample < self.tol)
            if converged_mask.all():
                break

            # Jacobian at the current q of every frame (frames move independently)
            J = self.fk.marker_jacobian(q.detach(), free_indices)
            J = J * weights_sqrt.view(1, 1, -1, 1)
            JtJ = torch.einsum('btmi,btmj->btij', J, J)
            Jtr = torch.einsum('btmi,btm->bti', J, r)

            # (J'J + lam I) dq = -J'r, with the damping lam of each frame
            eye = torch.eye(num_free, device=device, dtype=dtype)
            damping_mat = lam[..., None, None] * eye

            delta_q_free = torch.linalg.solve(JtJ + damping_mat, -Jtr)

            # A non-finite step stops the frame at its last q
            bad = ~torch.isfinite(delta_q_free).all(dim=-1)
            delta_q_free = torch.where(bad[..., None], torch.zeros_like(delta_q_free), delta_q_free)
            converged_mask = converged_mask | bad

            step_norm = delta_q_free.abs().max(dim=-1).values
            converged_mask = converged_mask | (step_norm < 1e-8)
            active_mask = ~converged_mask
            delta_q_free = delta_q_free * active_mask[..., None].float()
            if converged_mask.all():
                break

            delta_q = torch.zeros(B, T, self.num_coords, device=device, dtype=dtype)
            delta_q[..., free_indices] = delta_q_free
            q_new = q + delta_q

            markers_new = self.fk(q_new)
            r_new = (markers_new.reshape(B, T, -1) - markers_flat) * weights_sqrt
            cost_new_per_sample = (r_new ** 2).sum(dim=-1)

            # Accept steps that do not increase the cost (relative slack 1e-8) and have a finite cost
            improved = (cost_new_per_sample < cost_per_sample * (1 + 1e-8)) & active_mask
            improved = improved & torch.isfinite(cost_new_per_sample)

            q = torch.where(improved[..., None], q_new, q)
            markers_pred = torch.where(improved[..., None, None], markers_new, markers_pred)

            lam = torch.where(improved, (lam / 3.0).clamp(min=1e-7), (lam * 10.0).clamp(max=1e6))
            consecutive_rejects = torch.where(improved, torch.zeros_like(consecutive_rejects), consecutive_rejects + 1)
            converged_mask = converged_mask | (consecutive_rejects >= 3)

        q = torch.clamp(q, self._coord_lower.to(dtype=dtype), self._coord_upper.to(dtype=dtype))

        if requires_grad:
            q_opt = ImplicitIKFunction.apply(markers_target, q, self.fk, self.marker_weights, free_mask)
        else:
            q_opt = q.detach()

        info = {'iterations': iteration + 1, 'frac_converged': converged_mask.float().mean().item()}
        return q_opt, info


class ImplicitIKFunction(torch.autograd.Function):
    """Identity on the IK solution q* whose backward pass gives gradients to the target markers.

    At the optimum J^T W (FK(q*) - x) = 0, so dq*/dx = H^-1 J^T W with the Gauss-Newton Hessian H = J^T W J
    (J at q*, free coordinates only) and dL/dx = W J H^-1 dL/dq*. The backward pass returns this with H
    regularized by 1e-4 I. The final clamping to the coordinate ranges and frames that did not converge are not
    accounted for.
    """

    @staticmethod
    def forward(ctx, markers_target: torch.Tensor, q_opt: torch.Tensor, fk: ForwardKinematics,
                marker_weights: torch.Tensor, free_mask: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(q_opt, marker_weights, free_mask)
        ctx.fk = fk
        return q_opt

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor):
        q_opt, marker_weights, free_mask = ctx.saved_tensors
        B, T, _ = q_opt.shape

        free_indices = torch.where(free_mask)[0]
        num_free = len(free_indices)

        J = ctx.fk.marker_jacobian(q_opt.detach(), free_indices)

        weights_sqrt = torch.sqrt(marker_weights).repeat_interleave(3)
        J_weighted = J * weights_sqrt.view(1, 1, -1, 1)

        # H = J^T W J, regularized
        H = torch.einsum('btmi,btmj->btij', J_weighted, J_weighted)
        H = H + 1e-4 * torch.eye(num_free, device=q_opt.device, dtype=q_opt.dtype)

        grad_q_free = grad_q[..., free_indices]
        v = torch.linalg.solve(H, grad_q_free)

        # W J v = sqrt(W) (sqrt(W) J) v
        grad_markers_flat = torch.einsum('btmi,bti->btm', J_weighted, v) * weights_sqrt
        grad_markers = grad_markers_flat.reshape(B, T, -1, 3)

        return grad_markers, None, None, None, None
