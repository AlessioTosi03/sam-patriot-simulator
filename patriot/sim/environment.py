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

    Shared by the classical simulator and the Gymnasium environment so that
    both start every engagement from exactly the same initial condition.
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


def simulate_interception(
    missile_x0=None,
    target_x0=None,
    steps=1000,
    dt=0.05,
    N=3.5,
    max_accel=300.0,
    kill_radius=15.0
):
    """
    Simulates closed-loop interception between Patriot missile and target
    using discrete-time LTI state-space dynamics and ProNav guidance.
    
    Returns:
        missile_traj: np.ndarray of shape (k_final, 6)
        target_traj:  np.ndarray of shape (k_final, 6)
        los_history:  list of LOSState for each step
        intercepted:  bool (True if miss distance <= kill_radius)
        min_miss_distance: float (minimum distance reached in meters)
    """
    from .guidance import compute_pronav_acceleration

    if target_x0 is None:
        target_x0 = generate_random_target(min_range=12000.0, max_range=18000.0, max_altitude=15000.0)

    if missile_x0 is None:
        # Orient launcher towards detected target azimuth
        missile_x0 = initial_missile_state(target_x0)

    A, B = get_lti_matrices(dt)

    missile_state = missile_x0.copy()
    target_state = target_x0.copy()

    missile_traj = []
    target_traj = []
    los_history = []

    min_miss_distance = float('inf')
    intercepted = False

    u_target = np.array([0.0, 0.0, -9.81])

    for k in range(steps):
        missile_traj.append(missile_state.copy())
        target_traj.append(target_state.copy())

        # Guidance command via ProNav
        u_k, los_k = compute_pronav_acceleration(
            target_state=target_state,
            missile_state=missile_state,
            N=N,
            max_accel=max_accel,
            include_gravity=True
        )
        los_history.append(los_k)

        # Discrete-time state propagation under LTI dynamics
        missile_next = A @ missile_state + B @ u_k
        target_next = A @ target_state + B @ u_target

        # Sub-step closest approach (continuous-time truth, not sampled)
        d_min, t_min = closest_approach(
            missile_state[:3], missile_next[:3],
            target_state[:3], target_next[:3]
        )
        if d_min < min_miss_distance:
            min_miss_distance = d_min

        # Interpolated altitudes at the closest-approach instant: a proximity
        # fuse cannot fire if either body is already on the ground.
        z_target_cpa = target_state[2] + t_min * (target_next[2] - target_state[2])
        z_missile_cpa = missile_state[2] + t_min * (missile_next[2] - missile_state[2])

        if d_min <= kill_radius and z_target_cpa > 0.0 and z_missile_cpa > 0.0:
            intercepted = True
            break

        # Target reached the ground before being intercepted
        if target_next[2] <= 0.0:
            break

        # Missile impacted the ground: engagement is over (failed intercept)
        if missile_next[2] <= 0.0:
            break

        missile_state = missile_next
        target_state = target_next

    return (
        np.array(missile_traj),
        np.array(target_traj),
        los_history,
        intercepted,
        min_miss_distance
    )

