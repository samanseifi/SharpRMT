"""Symmetric 2x2 matrix logarithm and exponential, and the log-conformation update.

The solver writes the relaxing branch in the reference configuration (sharprmt.refconf). The transported
form is kept for comparison: psi = log b_e, with b_e the elastic Finger tensor of the upper-convected
Maxwell model,

    D b_e / Dt - L b_e - b_e L^T = -(b_e - I) / tau,     L_ij = d u_i / d x_j.

Tensors are passed as separate components and may be scalars or (Ny, Nx) fields.
"""
import numpy as np


# ── Log-conformation (Fattal & Kupferman 2004): b_e = exp(psi) stays positive definite ──

def _sym_eig2(a, b, c):
    """Eigen-decomposition of the symmetric 2x2 field [[a,b],[b,c]]: eigenvalues
    l1>=l2 and rotation angle theta (eigenvector e1 = (cos,sin) for l1)."""
    tr = 0.5 * (a + c)
    d = np.sqrt(np.maximum(0.25 * (a - c)**2 + b * b, 0.0))
    return tr + d, tr - d, 0.5 * np.arctan2(2.0 * b, a - c)


def sym_log(a, b, c):
    """Matrix log of symmetric 2x2 SPD field, returned as components."""
    l1, l2, th = _sym_eig2(a, b, c)
    f1 = np.log(np.maximum(l1, 1e-300)); f2 = np.log(np.maximum(l2, 1e-300))
    cs, sn = np.cos(th), np.sin(th)
    return (cs*cs*f1 + sn*sn*f2, cs*sn*(f1 - f2), sn*sn*f1 + cs*cs*f2)


def sym_exp(a, b, c):
    """Matrix exp of symmetric 2x2 field, returned as components (always SPD)."""
    l1, l2, th = _sym_eig2(a, b, c)
    f1 = np.exp(l1); f2 = np.exp(l2)
    cs, sn = np.cos(th), np.sin(th)
    return (cs*cs*f1 + sn*sn*f2, cs*sn*(f1 - f2), sn*sn*f1 + cs*cs*f2)


def logconf_local_rhs(p11, p12, p22, L11, L12, L21, L22, tau):
    """RHS of the homogeneous log-conformation evolution of psi=log(b_e):
    Dpsi/Dt = (Omega psi - psi Omega) + 2B + (1/tau)(exp(-psi) - I),
    with B (extension) and Omega (rotation) from the velocity gradient L
    decomposed in the eigenframe of psi (Fattal-Kupferman). 2x2 closed form."""
    l1, l2, th = _sym_eig2(p11, p12, p22)            # eigenvalues/frame of psi
    cs, sn = np.cos(th), np.sin(th)
    # M = R^T L R  in the eigenframe (R = [[cs,-sn],[sn,cs]])
    a11 = cs*L11 + sn*L21; a12 = cs*L12 + sn*L22
    a21 = -sn*L11 + cs*L21; a22 = -sn*L12 + cs*L22
    M11 = a11*cs + a12*sn; M12 = -a11*sn + a12*cs
    M21 = a21*cs + a22*sn; M22 = -a21*sn + a22*cs
    lam1 = np.exp(l1); lam2 = np.exp(l2)             # eigenvalues of b_e
    # eigenframe off-diagonal of Dpsi: ratio*(lam2 M12 + lam1 M21), where
    # ratio = (l2-l1)/(lam2-lam1) -> exp(-l1) in the degenerate limit l1=l2.
    # (At c=I this gives M12+M21, recovering Dpsi=2 sym(L); for l1!=l2 it is the
    # eigenvector-rotation rate -- both captured by one smooth expression.)
    denom = lam2 - lam1
    deg = np.abs(denom) < 1e-10
    ratio = np.where(deg, np.exp(-l1), (l2 - l1) / np.where(deg, 1.0, denom))
    inv_tau = 0.0 if tau == np.inf else 1.0/tau
    # eigenframe RHS: diagonal = 2*extension + relaxation; off-diagonal as above
    E11 = 2.0*M11 + inv_tau*(np.exp(-l1) - 1.0)
    E22 = 2.0*M22 + inv_tau*(np.exp(-l2) - 1.0)
    E12 = ratio * (lam2*M12 + lam1*M21)
    # rotate E back to lab frame: R E R^T
    r11 = cs*cs*E11 - 2.0*cs*sn*E12 + sn*sn*E22
    r12 = cs*sn*(E11 - E22) + (cs*cs - sn*sn)*E12
    r22 = sn*sn*E11 + 2.0*cs*sn*E12 + cs*cs*E22
    return r11, r12, r22


def logconf_local_step(p11, p12, p22, L11, L12, L21, L22, tau, dt):
    """Advance psi=log(b_e) one homogeneous step (RK2). Reconstruct b_e via sym_exp."""
    k1 = logconf_local_rhs(p11, p12, p22, L11, L12, L21, L22, tau)
    q1 = p11 + dt*k1[0]; q2 = p12 + dt*k1[1]; q3 = p22 + dt*k1[2]
    k2 = logconf_local_rhs(q1, q2, q3, L11, L12, L21, L22, tau)
    return (p11 + 0.5*dt*(k1[0]+k2[0]), p12 + 0.5*dt*(k1[1]+k2[1]),
            p22 + 0.5*dt*(k1[2]+k2[2]))


# ── Exact relaxation, combined with the stretch by Strang splitting: stable for any dt / tau ──

def relax_exact(p11, p12, p22, tau, dt):
    """Exact integration of the pure-relaxation sub-step of psi = log(b_e).

    The Finger tensor relaxes toward the identity,  d b_e/dt = -(1/tau)(b_e - I),
    whose closed-form solution is  b_e <- I + (b_e - I) exp(-dt/tau).  Returned in
    log form.  Unconditionally stable and SPD-preserving: the update is the convex
    blend (1-e) I + e b_e of two SPD tensors (0 < e = exp(-dt/tau) <= 1)."""
    if tau == np.inf or dt == 0.0:
        return p11, p12, p22
    b11, b12, b22 = sym_exp(p11, p12, p22)
    e = np.exp(-dt / tau)
    b11 = 1.0 + (b11 - 1.0) * e
    b12 = b12 * e
    b22 = 1.0 + (b22 - 1.0) * e
    return sym_log(b11, b12, b22)


def logconf_local_step_strang(p11, p12, p22, L11, L12, L21, L22, tau, dt):
    """Advance psi = log(b_e) one homogeneous step with Strang splitting:

        relax(dt/2)  ->  stretch(dt)  ->  relax(dt/2)

    where the relaxation half-steps are integrated EXACTLY (relax_exact) and the
    stretch full-step reuses the explicit RK2 step with tau=inf (the pure upper-
    convected stretch, which is not stiff -- it is bounded by the velocity-gradient
    CFL like advection).  2nd-order in dt and UNCONDITIONALLY stable in tau, unlike
    logconf_local_step.  For tau=inf it is byte-for-byte the explicit stretch step,
    so it reduces exactly to the pure-elastic (neo-Hookean-limit) integrator."""
    p11, p12, p22 = relax_exact(p11, p12, p22, tau, 0.5 * dt)
    p11, p12, p22 = logconf_local_step(p11, p12, p22, L11, L12, L21, L22, np.inf, dt)
    p11, p12, p22 = relax_exact(p11, p12, p22, tau, 0.5 * dt)
    return p11, p12, p22
