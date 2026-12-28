"""Linear effective-CFRP wing model. Lengths in m, forces in N, stress in Pa."""

import numpy as np

from .. import compat


def _wing_mesh(span, chord, thickness, nx, ny, nz):
    """Extrude tip plates above the wing and two spar brackets below it."""
    x = np.linspace(0, chord, nx + 1)
    y = np.linspace(-span / 2, span / 2, ny + 1)
    z = np.r_[-thickness, np.linspace(0, thickness, nz + 1), 2 * thickness]
    # Narrow outboard strips form the endplates, leaving the wing top clear.
    width = min(0.01, span / ny)
    yy = np.r_[y[0] - width, y, y[-1] + width]
    vertices = np.stack(np.meshgrid(x, yy, z, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = np.arange(len(vertices)).reshape(len(x), len(yy), len(z))
    i, j, k = np.indices((nx, ny + 2, nz + 2))
    tip = (j == 0) | (j == ny + 1)
    spar = i == nx // 3
    mount_offset = (ny - 1) // 3
    mount = spar & ((j == 1 + mount_offset) | (j == ny - mount_offset))
    keep = ((k > 0) & ((k <= nz) | tip)) | ((k == 0) & mount)
    regions = np.select(
        [k == 0, tip, spar, (k == 1) | (k == nz)],
        ["mount", "endplate", "spar", "skin"],
        default="core",
    )
    cells = np.stack(
        [
            grid[i[keep] + a, j[keep] + b, k[keep] + c]
            for a, b, c in np.ndindex(2, 2, 2)
        ],
        axis=1,
    )
    # Drop unused grid nodes so every free degree of freedom has stiffness.
    used, inverse = np.unique(cells.ravel(), return_inverse=True)
    mesh = compat.HexMesh(
        vertices=vertices[used], cells=inverse.reshape(-1, 8).astype(np.int32)
    )
    top = np.searchsorted(used, grid[:, 1:-1, nz + 1])
    return mesh, regions[keep], x, y, top


def _pad_weights(axis, stop):
    """Integrate linear hat functions over the final 150 mm ending at stop."""
    lo = np.maximum(axis[:-1], stop - 0.15)
    hi = np.minimum(axis[1:], stop)
    fraction = np.maximum(hi - lo, 0) / 0.15
    right = fraction * ((lo + hi) / 2 - axis[:-1]) / np.diff(axis)
    return np.r_[fraction - right, 0] + np.r_[0, right]


class WingStructFEMSolver:
    """Q1 solid box wing with x along chord, y along span and z upwards.

    span excludes the two outboard plates. The default clamps are the bracket
    bases. Supply a boolean nodal or per-DOF mask to replace them. All loads and
    displacements use interleaved xyz order. rho_elem may be scalar, per cell,
    or a dictionary overriding skin, core, spar, mount and endplate densities.
    """

    def __init__(
        self,
        span=1.4,
        chord=0.3,
        thickness=0.04,
        *,
        nx=6,
        ny=20,
        nz=3,
        E0=65e9,
        nu=0.3,
        penal=3.0,
        rho_elem=None,
        sigma_allow=500e6,
        clamped_mask=None,
        backend="auto",
    ):
        positive = (span, chord, thickness, E0, penal, sigma_allow)
        if not all(np.isfinite(v) and v > 0 for v in positive) or not -1 < nu < 0.5:
            raise ValueError("Invalid wing dimensions or material constants")
        if nx < 1 or ny < 2 or nz < 1:
            raise ValueError("Require nx, nz >= 1 and ny >= 2")
        self.mesh, self.regions, self.x, self.y, self.top = _wing_mesh(
            span, chord, thickness, nx, ny, nz
        )
        self.nodes = self.mesh.vertices
        self.tip = np.abs(self.nodes[:, 1]) >= span / 2
        if clamped_mask is None:
            clamped_mask = self.nodes[:, 2] < 0
        mask = np.asarray(clamped_mask, dtype=bool)
        if mask.shape == (len(self.nodes),):
            mask = np.repeat(mask, 3)
        self.mask = mask.reshape(self.nodes.size)
        if not self.mask.any():
            raise ValueError("Wing requires clamped supports")
        self.sigma_allow = sigma_allow
        if rho_elem is None or isinstance(rho_elem, dict):
            densities = dict(skin=1.0, core=0.3, spar=1.0, mount=1.0, endplate=1.0)
            if rho_elem and rho_elem.keys() - densities.keys():
                raise ValueError("Unknown wing region")
            densities.update(rho_elem or {})
            rho_elem = [densities[r] for r in self.regions]
        self.rho_elem = self._density(rho_elem).copy()
        # Positive densities keep K nonsingular and give the same rho**penal
        # factor in stiffness and stress, including the stress derivative.
        self.solid = compat.SolidSIMPAdjoint(
            self.mesh, E0=E0, E_min=0.0, nu=nu, penal=penal, backend=backend
        )

    def _density(self, rho):
        if rho is None:
            rho = self.rho_elem
        values = np.broadcast_to(np.asarray(rho, dtype=float), (self.mesh.n_elem,))
        if not np.all((values > 0) & (values <= 1)):
            raise ValueError("Relative densities must be in (0, 1]")
        return values

    def _rhs(self, f_ext):
        force = np.asarray(f_ext, dtype=float)
        if (
            force.shape not in (self.nodes.shape, (self.nodes.size,))
            or not np.isfinite(force).all()
        ):
            raise ValueError("Expected finite nodal xyz forces")
        return force.ravel()

    def compliance_and_grad(self, f_ext, rho_elem=None, *, compute_grad=True):
        """Return compliance, density gradient (or None) and nodal displacement."""
        c, grad, u = self.solid.compliance_and_grad(
            self._density(rho_elem),
            self._rhs(f_ext),
            self.mask,
            compute_grad=compute_grad,
        )
        return c, grad, u.reshape(-1, 3)

    def pnorm_mises_and_grad(
        self, f_ext, rho_elem=None, *, q_norm=6.0, compute_grad=True
    ):
        """Return the element-center stress p-norm in Pa and density derivative."""
        if not np.isfinite(q_norm) or q_norm < 1:
            raise ValueError("Expected a finite norm order >= 1")
        # The upstream stress objective uses unit-modulus C0. Linear elasticity
        # lets us restore Pa by scaling the RHS, before its stress regularization.
        return self.solid.pnorm_mises_and_grad(
            self._density(rho_elem),
            self._rhs(f_ext) * self.solid.E0,
            self.mask,
            q_norm=q_norm,
            stress_penal=self.solid.penal,
            compute_grad=compute_grad,
        )

    def solve_adjoint(self, rhs_adj, rho_elem=None):
        """Symmetric constrained stiffness permits the same primal linear solve."""
        return self.compliance_and_grad(rhs_adj, rho_elem, compute_grad=False)[2]

    def solve_statics(self, f_ext, rho_elem=None, *, q_norm=6.0):
        """One forward solve. delta_z is the largest absolute tip z displacement."""
        if not np.isfinite(q_norm) or q_norm < 1:
            raise ValueError("Expected a finite norm order >= 1")
        rho = self._density(rho_elem)
        c, _, u = self.compliance_and_grad(f_ext, rho, compute_grad=False)
        s = self.solid
        strain = np.einsum("eij,ej->ei", s.B_ctr, u.ravel()[s.h1_v.l2g])
        stress = (strain @ s.C0_voigt.T) * (s.E0 * rho**s.penal)[:, None]
        normal = stress[:, :3]
        diff = normal - np.roll(normal, 1, axis=1)
        vm = np.sqrt(0.5 * (diff**2).sum(axis=1) + 3 * (stress[:, 3:] ** 2).sum(axis=1))
        peak = float(vm.max())
        pnorm = peak * float(np.linalg.norm(vm / peak, ord=q_norm)) if peak else 0.0
        return dict(
            u_s=u,
            delta_z=float(np.abs(u[self.tip, 2]).max()),
            compliance=c,
            sigma_max=peak,
            pnorm_mises=pnorm,
            SF=self.sigma_allow / peak if peak else np.inf,
        )

    def min_jacobian(self, displacement):
        """Check deformed Q1 elements at all solid quadrature points."""
        space = self.solid.h1_v
        x = (self.nodes + displacement)[self.mesh.cells].reshape(-1, 2, 2, 2, 3)
        columns = []
        for axis in range(3):
            basis = [space.B1d] * 3
            basis[axis] = space.D1d
            columns.append(np.einsum("ai,bj,ck,eijkd->eabcd", *basis, x))
        minimum = float(np.linalg.det(np.stack(columns, axis=-1)).min())
        if not minimum > 0:
            raise ValueError("Invalid deformed solid Jacobian")
        return minimum

    def pad_load(self):
        """Consistent Q1 nodal forces for the outboard trailing corner pad."""
        if self.x[-1] < 0.15 or np.ptp(self.y) < 0.15:
            raise ValueError("Wing must accommodate the full 150 mm square pad")
        fx = _pad_weights(self.x, self.x[-1])
        fy = _pad_weights(self.y, self.y[-1])
        force = np.zeros_like(self.nodes)
        force[self.top, 2] = -200 * np.outer(fx, fy)
        return force

    def scrutineering_200N_test(self, rho_elem=None, *, point_load=False):
        """Independent downward tests, checking maximum vertical motion anywhere."""

        def check(force, limit):
            result = self.solve_statics(force, rho_elem)
            delta = float(np.abs(result["u_s"][:, 2]).max())
            return dict(delta_z=delta, limit=limit, passed=delta <= limit)

        pad = check(self.pad_load(), 0.010)
        checks = {"pad_200N": pad}
        if point_load:
            force = np.zeros_like(self.nodes)
            force[self.top[-1, -1], 2] = -50
            checks["point_50N"] = check(force, 0.005)
        return dict(**checks, passed=all(c["passed"] for c in checks.values()))
