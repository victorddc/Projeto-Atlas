import numpy as np
from simulations.constants import (
    TRACKER_RADIUS_CM,
    TRACKER_HALF_Z_CM,
    CALO_RADIUS_CM,
    CALO_HALF_Z_CM,
    MUON_RADIUS_CM,
    MUON_HALF_Z_CM,
)


def _normalize(vec):
    arr = np.array(vec, dtype=float)
    norm = np.linalg.norm(arr) + 1e-12
    return arr / norm


def charged_trajectory_from_pt_eta_phi(pt_gev, eta, phi, charge, b_field_t=2.0, radius_cm=300.0, half_z_cm=430.0, steps=120):
    """Extrapolate a charged particle in a uniform solenoidal field along z.

    The ROOT file does not contain tracker hits; this is a deterministic
    kinematic extrapolation from pT, eta, phi and charge. Distances are in cm.
    """
    pt_gev = max(float(pt_gev), 1e-6)
    eta = float(eta)
    phi = float(phi)
    q = 1.0 if float(charge) >= 0 else -1.0
    b = max(abs(float(b_field_t)), 1e-6)

    # R[m] = pT[GeV] / (0.3 * |q| * B[T])
    r_cm = (pt_gev / (0.3 * b)) * 100.0
    sinh_eta = float(np.sinh(eta))

    # Stop around the first detector envelope crossing.  This keeps high-pT
    # leptons as smooth arcs instead of artificial multi-turn helices.
    s_to_r = max(10.0, float(radius_cm) * 1.35)
    if abs(sinh_eta) > 1e-9:
        s_to_z = abs(float(half_z_cm) / sinh_eta) * 1.15
        s_target = max(10.0, min(s_to_r, s_to_z))
    else:
        s_target = s_to_r
    alpha_max = min(max(s_target / r_cm, 0.002), np.pi * 1.25)

    alphas = np.linspace(0.0, alpha_max, int(steps))
    points = []
    sin0, cos0 = np.sin(phi), np.cos(phi)
    for a in alphas:
        # Initial derivative is exactly (cos(phi), sin(phi), sinh(eta)).
        x = (r_cm / q) * (np.sin(phi + q * a) - sin0)
        y = -(r_cm / q) * (np.cos(phi + q * a) - cos0)
        z = r_cm * a * sinh_eta
        points.append((float(x), float(y), float(z)))
    return clip_trajectory_to_cylinder(points, radius_cm=radius_cm, half_z_cm=half_z_cm, stop_reason="detector_boundary")


def helical_trajectory(direction, charge, steps=120, radius=5.0, pitch_per_turn=15.0, turns=4.0):
    """Legacy generic helix. Prefer charged_trajectory_from_pt_eta_phi()."""
    v = _normalize(direction)
    perp = np.cross(v, [0.0, 0.0, 1.0]) if abs(v[2]) < 0.9 else np.cross(v, [0.0, 1.0, 0.0])
    perp = _normalize(perp)
    perp2 = _normalize(np.cross(v, perp))
    t = np.linspace(0.0, 2.0 * np.pi * turns, steps)
    q_sign = 1.0 if charge >= 0 else -1.0
    points = []
    for ti in t:
        axial = pitch_per_turn * (ti / (2.0 * np.pi))
        radial_x = radius * (np.cos(ti) * q_sign - q_sign)
        radial_y = radius * np.sin(ti)
        pos = v * axial + perp * radial_x + perp2 * radial_y
        points.append(tuple(float(x) for x in pos))
    return points


def straight_trajectory(direction, length=6.0, steps=60):
    u = _normalize(direction)
    t = np.linspace(0.0, float(length), int(steps))
    x = u[0] * t
    y = u[1] * t
    z = u[2] * t
    return list(zip(x.tolist(), y.tolist(), z.tolist()))


def trajectory_from_pt_eta_phi(pt_gev, eta, phi, length=500.0, steps=80):
    px = np.cos(phi)
    py = np.sin(phi)
    pz = np.sinh(eta)
    return straight_trajectory((px, py, pz), length=length, steps=steps)


def short_trajectory(direction, length=1.5, steps=20):
    return straight_trajectory(direction, length=length, steps=steps)


def clip_trajectory_to_cylinder(points, radius_cm, half_z_cm, stop_reason):
    kept = []
    for point in points:
        x, y, z = point
        r_xy = float(np.hypot(x, y))
        if r_xy > radius_cm or abs(z) > half_z_cm:
            if kept:
                return kept, stop_reason
            return [point], stop_reason
        kept.append(point)
    return kept, "within_volume"


def trim_trajectory_to_detector(points):
    kept, reason = clip_trajectory_to_cylinder(points, radius_cm=MUON_RADIUS_CM, half_z_cm=MUON_HALF_Z_CM, stop_reason="out_of_acceptance")
    crossed_tracker = any(np.hypot(x, y) >= TRACKER_RADIUS_CM or abs(z) >= TRACKER_HALF_Z_CM for x, y, z in kept)
    crossed_calo = any(np.hypot(x, y) >= CALO_RADIUS_CM or abs(z) >= CALO_HALF_Z_CM for x, y, z in kept)
    if reason == "within_volume":
        if crossed_calo:
            reason = "hit_calo"
        elif crossed_tracker:
            reason = "hit_tracker"
        else:
            reason = "contained"
    return kept, reason
