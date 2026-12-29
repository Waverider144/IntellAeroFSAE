"""Surface maps with flat design vectors and matrix-free reverse products.

Coordinates are row vectors (x downstream, y spanwise, z up). Lengths use
one consistent unit throughout a map. All angles are in radians.
"""

from operator import index

import numpy as np
from scipy.special import comb


def _array(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite array of shape {shape}, got {a.shape}")
    return a


def _bernstein(t, count):
    i = np.arange(count)
    t = t[:, None]
    return comb(count - 1, i) * t**i * (1 - t) ** (count - 1 - i)


class _Surface:
    def as_torch_module(self, objective=None):
        """Return a first-order nn.Module taking a flat design tensor.

        Without an objective the output is the surface. A scalar callback
        objective(surface, compute_grad=...) returns (value, surface_seed)
        when active and just value otherwise. For a composite the callback
        also takes stiffness after surface and returns a third stiffness seed.
        The bridge evaluates NumPy callbacks on the host.
        """
        import torch

        param = self

        class SurfaceFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x.new_tensor(param.eval_surface(x.detach().cpu().numpy()))

            @staticmethod
            def backward(ctx, seed):
                (x,) = ctx.saved_tensors
                grad = param.vjp(x.detach().cpu().numpy(), seed.detach().cpu().numpy())
                return x.new_tensor(grad)

        def evaluate(x, compute_grad=True):
            args = [param.eval_surface(x)]
            if isinstance(param, CompositeAeroStructParam):
                args.append(param.eval_structure(x))
            result = objective(*args, compute_grad=compute_grad)
            if not compute_grad:
                return result
            value, *seeds = result
            return value, param.vjp(x, *seeds)

        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if objective is not None:
                    from .. import compat

                    self.loss = compat.AdjointObjectiveModule(evaluate)

            def forward(self, x, *, compute_grad=True):
                if not x.is_floating_point():
                    raise TypeError("expected a floating-point design tensor")
                if not compute_grad:
                    x = x.detach()
                if objective is not None:
                    return self.loss(x)
                return SurfaceFunction.apply(x)

        return Module()


class FFDCage(_Surface):
    """Tensor-product Bernstein cage with physical displacement variables.

    bounds has three (min, max) rows or two opposite corners. Points outside
    the box are unchanged. Control displacements flatten in (nx, ny, nz, 3)
    order. fixed_mask freezes whole points or individual components. Setting
    symmetry_axis to 0, 1 or 2 projects paired controls onto mirror symmetry
    about the box midplane and freezes both partners of a fixed component.
    """

    def __init__(self, surface, bounds, shape, *, fixed_mask=None, symmetry_axis=None):
        self.shape = tuple(map(index, shape))
        if len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError("expected three positive control counts")
        self.reference = _array(surface, (len(surface), 3)).copy()
        if not self.reference.size:
            raise ValueError("expected at least one surface point")
        box = np.asarray(bounds, dtype=float)
        if box.shape == (2, 3):
            box = box.T
        lo, hi = _array(box, (3, 2)).T
        if np.any(hi <= lo):
            raise ValueError("each cage extent must be positive")
        uvw = (self.reference - lo) / (hi - lo)
        outside = ((uvw < 0) | (uvw > 1)).any(axis=1)
        uvw[outside] = 0
        bases = [_bernstein(t, n) for t, n in zip(uvw.T, self.shape)]
        self.n_design = 3 * int(np.prod(self.shape))
        self.B = np.einsum("ni,nj,nk->nijk", *bases).reshape(len(uvw), -1)
        self.B[outside] = 0
        self.fixed = np.zeros(self.shape + (3,), dtype=bool)
        if fixed_mask is not None:
            mask = np.asarray(fixed_mask, dtype=bool)
            if mask.shape in ((self.n_design // 3,), (self.n_design // 3, 3)):
                mask = mask.reshape(self.shape + (-1,))
            if mask.shape == self.shape:
                mask = mask[..., None]
            self.fixed[:] = mask
        self.symmetry_axis = symmetry_axis
        if symmetry_axis is not None:
            if symmetry_axis not in (0, 1, 2):
                raise ValueError("invalid symmetry axis")
            self.fixed |= np.flip(self.fixed, symmetry_axis)
            self._sign = np.ones(3)
            self._sign[symmetry_axis] = -1

    def _project(self, controls):
        # Both projections are self-adjoint and the paired mask commutes
        # with reflection, so the same operation applies in reverse.
        u = controls.reshape(self.fixed.shape)
        if self.symmetry_axis is not None:
            u = (u + self._sign * np.flip(u, self.symmetry_axis)) * 0.5
        return np.where(self.fixed, 0.0, u).reshape(-1, 3)

    def eval_surface(self, x_d):
        u = _array(x_d, (self.n_design,))
        return self.reference + self.B @ self._project(u)

    def vjp(self, x_d, dL_dXs):
        _array(x_d, (self.n_design,))
        seed = _array(dL_dXs, self.reference.shape)
        return self._project(self.B.T @ seed).ravel()


class CSTAirfoil(_Surface):
    """Kulfan section with signed upper then lower weights and full TE thickness.

    Weights are dimensionless, thickness is dimensional. Cosine spacing
    traverses upper TE to the shared LE and back along the lower surface.
    The last-to-first edge closes a blunt TE and collapses for zero thickness.
    With span stations, rows are grouped by station in (x, y, z) order.
    Otherwise the result is a single (x, z) section.
    """

    def __init__(self, n_weights, *, chord=1.0, n_points=81, span_stations=None):
        n, m = index(n_weights), index(n_points)
        if n < 1 or m < 3 or not np.isfinite(chord) or chord <= 0:
            raise ValueError("invalid CST weight count, point count or chord")
        self.n_design = 2 * n + 1
        t = (1 - np.cos(np.linspace(0, np.pi, m))) / 2
        shape = (chord * np.sqrt(t) * (1 - t))[:, None] * _bernstein(t, n)
        self._dz = np.zeros((2 * m - 1, self.n_design))
        self._dz[:m, :n] = shape[::-1]
        self._dz[m:, n : 2 * n] = shape[1:]
        self._dz[:, -1] = np.r_[t[::-1], -t[1:]] / 2
        self._x = chord * np.r_[t[::-1], t[1:]]
        self.stations = None
        if span_stations is None:
            self.surface_shape = (len(self._x), 2)
        else:
            self.stations = _array(span_stations, (len(span_stations),)).copy()
            if not self.stations.size:
                raise ValueError("expected at least one span station")
            self.surface_shape = (self.stations.size * len(self._x), 3)

    def eval_surface(self, x_d):
        z = self._dz @ _array(x_d, (self.n_design,))
        if self.stations is None:
            return np.column_stack((self._x, z))
        result = np.empty(self.surface_shape).reshape(len(self.stations), -1, 3)
        result[..., 0] = self._x
        result[..., 1] = self.stations[:, None]
        result[..., 2] = z
        return result.reshape(self.surface_shape)

    def vjp(self, x_d, dL_dXs):
        _array(x_d, (self.n_design,))
        dz = _array(dL_dXs, self.surface_shape)[:, -1]
        return self._dz.T @ dz.reshape(-1, len(self._x)).sum(axis=0)


class CamberThicknessCST(_Surface):
    """Decoupled chordwise camber and thickness CST section with analytical VJP.

    Design vector order is [camber_weights (n_camber), thickness_weights
    (n_thickness), te_thickness]. Camber weights deform the mean camber line
    z_c(t) without altering section thickness, while thickness weights and
    te_thickness scale the symmetric half-thickness envelope z_t(t).
    """

    def __init__(
        self,
        n_camber=4,
        n_thickness=3,
        *,
        chord=1.0,
        n_points=81,
        span_stations=None,
        min_thickness_ratio=0.06,
    ):
        n_c, n_t, m = index(n_camber), index(n_thickness), index(n_points)
        if (
            n_c < 1
            or n_t < 1
            or m < 3
            or not np.isfinite(chord)
            or chord <= 0
            or not np.isfinite(min_thickness_ratio)
            or min_thickness_ratio < 0
        ):
            raise ValueError("invalid CamberThicknessCST counts, chord or min_thickness_ratio")

        self.n_camber = n_c
        self.n_thickness = n_t
        self.chord = float(chord)
        self.min_thickness_ratio = float(min_thickness_ratio)
        self.n_design = n_c + n_t + 1

        t = (1.0 - np.cos(np.linspace(0.0, np.pi, m))) / 2.0
        self._t = t
        self._c_basis = (self.chord * t * (1.0 - t))[:, None] * _bernstein(t, n_c)
        self._t_basis = (0.5 * self.chord * np.sqrt(t) * (1.0 - t))[:, None] * _bernstein(t, n_t)

        self._dz = np.zeros((2 * m - 1, self.n_design))
        self._dz[:m, :n_c] = self._c_basis[::-1]
        self._dz[m:, :n_c] = self._c_basis[1:]
        self._dz[:m, n_c : n_c + n_t] = self._t_basis[::-1]
        self._dz[m:, n_c : n_c + n_t] = -self._t_basis[1:]
        self._dz[:, -1] = np.r_[t[::-1], -t[1:]] / 2.0

        self._x = self.chord * np.r_[t[::-1], t[1:]]
        self.stations = None
        if span_stations is None:
            self.surface_shape = (len(self._x), 2)
        else:
            self.stations = _array(span_stations, (len(span_stations),)).copy()
            if not self.stations.size:
                raise ValueError("expected at least one span station")
            self.surface_shape = (self.stations.size * len(self._x), 3)

    def camber_line(self, x_d):
        """Return (m, 2) chordwise (x, z_c) points of the mean camber line."""
        x = _array(x_d, (self.n_design,))
        zc = self._c_basis @ x[: self.n_camber]
        return np.column_stack((self.chord * self._t, zc))

    def thickness_distribution(self, x_d):
        """Return (m, 2) chordwise (x, thickness) points independent of camber."""
        x = _array(x_d, (self.n_design,))
        n_c, n_t = self.n_camber, self.n_thickness
        wt = x[n_c : n_c + n_t]
        te = x[-1]
        thick = 2.0 * (self._t_basis @ wt) + te * self._t
        return np.column_stack((self.chord * self._t, thick))

    def thickness_constraint(self, x_d):
        """Return (margin >= 0, analytical grad) enforcing interior t/c >= min_thickness_ratio."""
        x = _array(x_d, (self.n_design,))
        n_c, n_t = self.n_camber, self.n_thickness
        wt = x[n_c : n_c + n_t]
        te = x[-1]
        ratio = (2.0 * (self._t_basis @ wt) + te * self._t) / self.chord
        interior = (self._t >= 0.15) & (self._t <= 0.85)
        idxs = np.flatnonzero(interior)
        if not idxs.size:
            idxs = np.array([len(self._t) // 2])
        idx = int(idxs[int(np.argmin(ratio[idxs]))])
        margin = float(ratio[idx] - self.min_thickness_ratio)
        grad = np.zeros(self.n_design)
        grad[n_c : n_c + n_t] = 2.0 * self._t_basis[idx] / self.chord
        grad[-1] = self._t[idx] / self.chord
        return margin, grad

    def safe_bounds(
        self,
        x_d,
        *,
        camber_radius=0.22,
        thickness_radius=0.06,
        te_radius=0.0,
        min_t_weight=0.08,
    ):
        """Return (lower, upper) design bounds guaranteeing strictly positive interior thickness."""
        x = _array(x_d, (self.n_design,))
        n_c, n_t = self.n_camber, self.n_thickness
        lo = np.empty(self.n_design)
        hi = np.empty(self.n_design)
        lo[:n_c] = x[:n_c] - camber_radius
        hi[:n_c] = x[:n_c] + camber_radius
        lo[n_c : n_c + n_t] = np.maximum(min_t_weight, x[n_c : n_c + n_t] - thickness_radius)
        hi[n_c : n_c + n_t] = np.maximum(lo[n_c : n_c + n_t], x[n_c : n_c + n_t] + thickness_radius)
        lo[-1] = max(0.0, x[-1] - te_radius)
        hi[-1] = max(lo[-1], x[-1] + te_radius)
        return lo, hi

    def eval_surface(self, x_d):
        z = self._dz @ _array(x_d, (self.n_design,))
        if self.stations is None:
            return np.column_stack((self._x, z))
        result = np.empty(self.surface_shape).reshape(len(self.stations), -1, 3)
        result[..., 0] = self._x
        result[..., 1] = self.stations[:, None]
        result[..., 2] = z
        return result.reshape(self.surface_shape)

    def vjp(self, x_d, dL_dXs):
        _array(x_d, (self.n_design,))
        dz = _array(dL_dXs, self.surface_shape)[:, -1]
        return self._dz.T @ dz.reshape(-1, len(self._x)).sum(axis=0)


class MultiElementWingParam(_Surface):
    """Rig fixed point clouds or independent parametric wing elements.

    Design blocks in element order are [shape variables, alpha, gap, overlap].
    Rotate about the spanwise line through the given world pivot, then
    translate by (-overlap, 0, gap). Input sections in (x, z) lie at y=0.
    The result stacks all transformed elements in three dimensions.
    """

    def __init__(self, elements, pivots):
        if len(elements) == 0:
            raise ValueError("expected at least one wing element")
        self.pivots = _array(pivots, (len(elements), 3)).copy()
        self.elements = []
        self.n_design = 0
        for element in elements:
            if not hasattr(element, "eval_surface"):
                element = np.array(element, dtype=float, copy=True)
                if element.ndim != 2 or element.shape[1] not in (2, 3):
                    raise ValueError("expected (x, z) or (x, y, z) rows")
            self.elements.append(element)
            self.n_design += getattr(element, "n_design", 0) + 3

    def _blocks(self, x_d):
        x = _array(x_d, (self.n_design,))
        start = 0
        for element, pivot in zip(self.elements, self.pivots):
            end = start + getattr(element, "n_design", 0)
            shape = x[start:end]
            alpha, gap, overlap = x[end : end + 3]
            start = end + 3
            points = element.eval_surface(shape) if shape.size else element
            planar = points.shape[1] == 2
            if planar:
                points = np.insert(points, 1, 0.0, axis=1)
            c, s = np.cos(alpha), np.sin(alpha)
            rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
            arm = (points - pivot) @ rotation
            origin = pivot + [-overlap, 0, gap]
            yield element, shape, planar, rotation, arm, origin

    def eval_surface(self, x_d):
        return np.vstack([arm + origin for *_, arm, origin in self._blocks(x_d)])

    def vjp(self, x_d, dL_dXs):
        seed = _array(dL_dXs, (len(dL_dXs), 3))
        parts = []
        for element, shape, planar, rotation, arm, _ in self._blocks(x_d):
            v, seed = seed[: len(arm)], seed[len(arm) :]
            if len(v) != len(arm):
                raise ValueError("missing surface seeds")
            if shape.size:
                local = v @ rotation.T
                parts.append(element.vjp(shape, local[:, [0, 2]] if planar else local))
            angle = v[:, 0] @ arm[:, 2] - v[:, 2] @ arm[:, 0]
            parts.append([angle, v[:, 2].sum(), -v[:, 0].sum()])
        if len(seed):
            raise ValueError("extra surface seeds")
        return np.concatenate(parts)


class CompositeAeroStructParam(_Surface):
    """Append structural variables to a geometry map.

    Stiffness factors are x_struct ** powers. Use 1 for direct laminate
    parameters and a SIMP exponent for densities bounded in [0, 1].
    The undeformed surface is independent of stiffness. Pass the structural
    cotangent from the coupled solver separately to include its contribution.
    """

    def __init__(self, geometry, n_struct, *, powers=1.0):
        self.geometry = geometry
        self.powers = np.broadcast_to(np.asarray(powers, float), (index(n_struct),))
        if not np.isfinite(self.powers).all() or np.any(self.powers < 1):
            raise ValueError("stiffness powers must be finite and at least one")
        self.n_design = geometry.n_design + len(self.powers)

    def split(self, x_d):
        x = _array(x_d, (self.n_design,))
        n = self.geometry.n_design
        return x[:n], x[n:]

    def eval_surface(self, x_d):
        return self.geometry.eval_surface(self.split(x_d)[0])

    def eval_structure(self, x_d):
        return self.split(x_d)[1] ** self.powers

    def vjp(self, x_d, dL_dXs, dL_dstiffness=None):
        shape, structural = self.split(x_d)
        grad = np.zeros_like(structural)
        if dL_dstiffness is not None:
            seed = _array(dL_dstiffness, structural.shape)
            grad = seed * self.powers * structural ** (self.powers - 1)
        return np.concatenate((self.geometry.vjp(shape, dL_dXs), grad))
