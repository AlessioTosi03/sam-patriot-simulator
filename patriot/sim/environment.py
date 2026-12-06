import numpy as np


def closest_approach(p0, p1, q0, q1):
    """
    Minimum distance between the missile and the target *within* one discrete
    integration step, assuming rectilinear motion between the two samples.

    With dt = 0.05 s and closing speeds of ~1500 m/s the two bodies move up to
    ~75 m per sample, so sampling the distance only at k and k+1 systematically
    over-estimates the miss distance (and under-estimates the kill rate).

    Returns:
        (distance, t_star) where t_star in [0, 1] is the normalized time of
        closest approach inside the step.
    """
    d0 = p0 - q0
    dv = (p1 - q1) - d0
    dd = float(dv @ dv)
    if dd < 1e-12:
        return float(np.linalg.norm(d0)), 0.0
    t_star = float(np.clip(-float(d0 @ dv) / dd, 0.0, 1.0))
    return float(np.linalg.norm(d0 + t_star * dv)), t_star


def initial_missile_state(target_state):
    """
    Patriot launcher state aimed at the target azimuth.

    Shared by the Gymnasium environment and the training pipeline so that
    every engagement starts from exactly the same initial condition.
    """
    r_xy = float(np.hypot(target_state[0], target_state[1]))
    dir_x = target_state[0] / r_xy if r_xy > 1e-3 else 0.7071
    dir_y = target_state[1] / r_xy if r_xy > 1e-3 else 0.7071
    return np.array([0.0, 0.0, 0.0, 500.0 * dir_x, 500.0 * dir_y, 700.0])


def generate_random_target(max_range=60000.0, min_range=20000.0, max_altitude=25000.0, rng=None):
    """
    Generate a realistic Cartesian state vector [x, y, z, vx, vy, vz]
    for an endoatmospheric threat targeting the origin (0, 0, 0).
    """
    rand_uniform = rng.uniform if rng is not None else np.random.uniform
    rand_normal = rng.normal if rng is not None else np.random.normal

    # Position and velocity in spherical/polar coordinates
    r_xy = rand_uniform(min_range, max_range)
    azimuth = rand_uniform(0, 2 * np.pi)
    x = r_xy * np.cos(azimuth)
    y = r_xy * np.sin(azimuth)
    z = rand_uniform(15000.0, max_altitude)

    # Ballistic trajectory pointing towards origin
    speed = rand_normal(1200.0, 200.0)
    gamma = rand_uniform(-75.0, -45.0) * (np.pi / 180.0)
    angle_to_origin = np.arctan2(-y, -x)
    heading = angle_to_origin + rand_normal(0, 0.05)

    v_x = speed * np.cos(gamma) * np.cos(heading)
    v_y = speed * np.cos(gamma) * np.sin(heading)
    v_z = speed * np.sin(gamma)

    return np.array([x, y, z, v_x, v_y, v_z])


def get_lti_matrices(dt: float):
    """
    Returns discrete-time LTI state transition matrix A (6x6)
    and control input matrix B (6x3) for 3D state vector [x, y, z, vx, vy, vz]^T
    and acceleration control input u = [ax, ay, az]^T:
    
        x(k+1) = A * x(k) + B * u(k)
    """
    A = np.eye(6)
    A[0, 3] = dt
    A[1, 4] = dt
    A[2, 5] = dt

    B = np.zeros((6, 3))
    B[0, 0] = 0.5 * (dt ** 2)
    B[1, 1] = 0.5 * (dt ** 2)
    B[2, 2] = 0.5 * (dt ** 2)
    B[3, 0] = dt
    B[4, 1] = dt
    B[5, 2] = dt

    return A, B

