"""
Core physics engine for 3D hard sphere molecular dynamics.
All collision logic is JIT-compiled with Numba for performance.
"""

import numpy as np
from numba import njit, float64
from typing import Tuple


# ============================================================================
# PHYSICAL CONSTANTS
# ============================================================================

# Hard sphere diameter (can be set to 1.0 for reduced units)
DEFAULT_DIAMETER = 1.0
DEFAULT_RADIUS = DEFAULT_DIAMETER / 2.0


# ============================================================================
# JIT-COMPILED COLLISION LOGIC
# ============================================================================

@njit(cache=True)
def compute_pair_collision_time(
    r1: np.ndarray,
    r2: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    diameter: float = DEFAULT_DIAMETER
) -> Tuple[float, bool]:
    """
    Compute time to next collision between two spheres.

    For spheres with positions r1, r2 and velocities v1, v2,
    the collision occurs when |r1 + v1*t - (r2 + v2*t)| = diameter

    This is a quadratic equation: a*t^2 + b*t + c = 0
    where:
        a = |v12|^2
        b = r12 · v12
        c = |r12|^2 - diameter^2

    We want the smallest positive root.

    Args:
        r1, r2: Position vectors (3,)
        v1, v2: Velocity vectors (3,)
        diameter: Sphere diameter

    Returns:
        (collision_time, will_collide)
        collision_time: Time until collision (inf if no collision)
        will_collide: True if spheres will collide
    """
    INF = np.inf

    # Relative position and velocity
    r12 = r1 - r2
    v12 = v1 - v2

    # Quadratic coefficients
    a = np.dot(v12, v12)

    # If a = 0, spheres are moving parallel (no collision unless overlapping)
    if a < 1e-14:
        return INF, False

    b = np.dot(r12, v12)
    c = np.dot(r12, r12) - diameter * diameter

    # Discriminant: b^2 - 4ac
    # For collision, need discriminant >= 0
    discriminant = b * b - a * c

    if discriminant < 0:
        return INF, False

    # If already overlapping (c < 0), collision has "already happened"
    # This can occur during initialization
    if c < -1e-14:
        return INF, False

    # Two possible solutions: t = (-b ± sqrt(b^2 - 4ac)) / (2a)
    # We want the smallest positive root

    sqrt_disc = np.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / a
    t2 = (-b + sqrt_disc) / a

    # Return the smallest positive time
    if t1 > 1e-14:
        return t1, True
    elif t2 > 1e-14:
        return t2, True
    else:
        return INF, False


@njit(cache=True)
def compute_pair_collision_time_periodic(
    r1: np.ndarray,
    r2: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    box_size: float,
    diameter: float = DEFAULT_DIAMETER
) -> Tuple[float, bool]:
    """
    Compute time to next collision between two spheres with periodic BCs.

    For periodic boundaries, we need to consider all periodic images
    of particle 2 when checking for collisions with particle 1.

    Using minimum image convention: check the closest image of r2.

    Args:
        r1, r2: Position vectors (3,)
        v1, v2: Velocity vectors (3,)
        box_size: Cubic box side length
        diameter: Sphere diameter

    Returns:
        (collision_time, will_collide)
    """
    INF = np.inf

    # Apply minimum image convention to find closest image
    r12 = r1 - r2

    # Minimum image: each component should be in [-box_size/2, box_size/2]
    half_box = box_size * 0.5
    for i in range(3):
        while r12[i] > half_box:
            r12[i] -= box_size
        while r12[i] < -half_box:
            r12[i] += box_size

    # Relative velocity
    v12 = v1 - v2

    # Same quadratic solution as regular case
    a = np.dot(v12, v12)

    if a < 1e-14:
        return INF, False

    b = np.dot(r12, v12)
    c = np.dot(r12, r12) - diameter * diameter

    discriminant = b * b - a * c

    if discriminant < 0:
        return INF, False

    if c < -1e-14:
        return INF, False

    sqrt_disc = np.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / a
    t2 = (-b + sqrt_disc) / a

    if t1 > 1e-14:
        return t1, True
    elif t2 > 1e-14:
        return t2, True
    else:
        return INF, False


@njit(cache=True)
def resolve_elastic_collision(
    v1: np.ndarray,
    v2: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Update velocities after elastic hard sphere collision.

    For equal mass spheres, velocity exchange is:
        v1' = v1 - dot(v1-v2, r1-r2) / |r1-r2|^2 * (r1-r2)
        v2' = v2 - dot(v2-v1, r2-r1) / |r2-r1|^2 * (r2-r1)

    This conserves both momentum and kinetic energy.

    Args:
        v1, v2: Initial velocity vectors (3,)
        r1, r2: Position vectors at collision (3,)

    Returns:
        (v1_new, v2_new): Updated velocity vectors
    """
    r12 = r1 - r2
    v12 = v1 - v2

    r12_sq = np.dot(r12, r12)

    if r12_sq < 1e-14:
        return v1.copy(), v2.copy()

    # Impulse scalar (for equal masses, m1 = m2 = 1)
    # J = 2 * m1 * m2 / (m1 + m2) * dot(v12, r12) / |r12|^2
    # For m1 = m2: J = dot(v12, r12) / |r12|^2

    dot_product = np.dot(v12, r12)
    impulse = dot_product / r12_sq

    v1_new = v1 - impulse * r12
    v2_new = v2 + impulse * r12

    return v1_new, v2_new


@njit(cache=True)
def compute_wall_collision_time(
    r: np.ndarray,
    v: np.ndarray,
    box_size: float,
    radius: float = DEFAULT_RADIUS
) -> Tuple[float, int]:
    """
    Compute time to next wall collision for a single sphere.

    For a sphere at position r with velocity v in a box [0, box_size]^3,
    we check each of the 6 walls and return the earliest positive time.

    Args:
        r: Position vector (3,)
        v: Velocity vector (3,)
        box_size: Cubic box side length
        radius: Sphere radius

    Returns:
        (collision_time, wall_axis)
        collision_time: Time until wall collision
        wall_axis: 0, 1, 2 for x, y, z walls (direction encoded in sign)
    """
    INF = np.inf
    min_time = INF
    wall_axis = -1

    for i in range(3):
        # Check lower wall (r_i = radius)
        if v[i] < 0:
            t = (radius - r[i]) / v[i]
            if t > 1e-14 and t < min_time:
                min_time = t
                wall_axis = i

        # Check upper wall (r_i = box_size - radius)
        if v[i] > 0:
            t = (box_size - radius - r[i]) / v[i]
            if t > 1e-14 and t < min_time:
                min_time = t
                wall_axis = i

    return min_time, wall_axis


@njit(cache=True)
def resolve_wall_collision(
    v: np.ndarray,
    wall_axis: int
) -> np.ndarray:
    """
    Update velocity after wall collision (specular reflection).

    Args:
        v: Velocity vector (3,)
        wall_axis: Axis of wall collision (0=x, 1=y, 2=z)

    Returns:
        v_new: Velocity vector after reflection
    """
    v_new = v.copy()

    if 0 <= wall_axis < 3:
        v_new[wall_axis] = -v_new[wall_axis]

    return v_new


# ============================================================================
# PERIODIC BOUNDARY HELPERS
# ============================================================================

@njit(cache=True)
def apply_minimum_image(
    r: np.ndarray,
    box_size: float
) -> np.ndarray:
    """
    Apply minimum image convention to a position vector.
    Ensures each component is in [-box_size/2, box_size/2].

    Args:
        r: Position vector (3,)
        box_size: Box side length

    Returns:
        r_folded: Position with minimum image applied
    """
    half_box = box_size * 0.5
    r_folded = r.copy()

    for i in range(3):
        while r_folded[i] > half_box:
            r_folded[i] -= box_size
        while r_folded[i] < -half_box:
            r_folded[i] += box_size

    return r_folded


@njit(cache=True)
def wrap_position(
    r: np.ndarray,
    box_size: float
) -> np.ndarray:
    """
    Wrap a position into the primary box [0, box_size]^3.

    Args:
        r: Position vector (3,)
        box_size: Box side length

    Returns:
        r_wrapped: Wrapped position vector
    """
    r_wrapped = r.copy()

    for i in range(3):
        while r_wrapped[i] >= box_size:
            r_wrapped[i] -= box_size
        while r_wrapped[i] < 0:
            r_wrapped[i] += box_size

    return r_wrapped


@njit(cache=True)
def wrap_positions_inplace(
    positions: np.ndarray,
    box_size: float
) -> None:
    """
    Wrap all positions into the primary box in-place.

    Args:
        positions: Array of shape (N, 3)
        box_size: Box side length
    """
    n = positions.shape[0]

    for i in range(n):
        for j in range(3):
            while positions[i, j] >= box_size:
                positions[i, j] -= box_size
            while positions[i, j] < 0:
                positions[i, j] += box_size


# ============================================================================
# ENERGY CALCULATIONS
# ============================================================================

@njit(cache=True)
def compute_kinetic_energy(
    velocities: np.ndarray
) -> float:
    """
    Compute total kinetic energy of the system.
    KE = 0.5 * sum(v^2) for unit mass particles.

    Args:
        velocities: Array of shape (N, 3)

    Returns:
        Total kinetic energy
    """
    n = velocities.shape[0]
    ke = 0.0

    for i in range(n):
        v_sq = velocities[i, 0]**2 + velocities[i, 1]**2 + velocities[i, 2]**2
        ke += 0.5 * v_sq

    return ke


@njit(cache=True)
def compute_temperature(
    velocities: np.ndarray
) -> float:
    """
    Compute instantaneous temperature from kinetic energy.
    For 3D hard spheres: KE = (3/2) * N * k_B * T
    In reduced units with k_B = 1: T = KE / (1.5 * N)

    Args:
        velocities: Array of shape (N, 3)

    Returns:
        Temperature in reduced units
    """
    n = velocities.shape[0]
    ke = compute_kinetic_energy(velocities)
    return ke / (1.5 * n)


@njit(cache=True)
def compute_mean_squared_displacement(
    positions: np.ndarray,
    initial_positions: np.ndarray,
    box_size: float
) -> float:
    """
    Compute mean squared displacement from initial positions.
    Accounts for periodic boundary conditions.

    Args:
        positions: Current positions (N, 3)
        initial_positions: Initial positions (N, 3)
        box_size: Box side length

    Returns:
        MSD = mean(|r(t) - r(0)|^2)
    """
    n = positions.shape[0]
    msd = 0.0

    for i in range(n):
        dr = positions[i] - initial_positions[i]

        # Apply minimum image convention
        for j in range(3):
            while dr[j] > box_size * 0.5:
                dr[j] -= box_size
            while dr[j] < -box_size * 0.5:
                dr[j] += box_size

        msd += np.dot(dr, dr)

    return msd / n


@njit(cache=True)
def rescale_velocities(
    velocities: np.ndarray,
    current_temp: float,
    target_temp: float
) -> np.ndarray:
    """
    Rescale velocities to achieve target temperature.

    Args:
        velocities: Array of shape (N, 3)
        current_temp: Current system temperature
        target_temp: Target temperature

    Returns:
        Rescaled velocities (new array)
    """
    if current_temp < 1e-14:
        scale = 1.0
    else:
        scale = np.sqrt(target_temp / current_temp)

    return velocities * scale


# ============================================================================
# PAIR CORRELATION (for g(r) calculation)
# ============================================================================

@njit(cache=True)
def compute_pair_distances(
    positions: np.ndarray,
    box_size: float
) -> np.ndarray:
    """
    Compute all pair distances with minimum image convention.
    Returns a flattened array of distances.

    Args:
        positions: Array of shape (N, 3)
        box_size: Box side length

    Returns:
        distances: Array of all unique pair distances (N*(N-1)/2 elements)
    """
    n = positions.shape[0]
    n_pairs = n * (n - 1) // 2
    distances = np.empty(n_pairs, dtype=np.float64)

    idx = 0
    half_box = box_size * 0.5

    for i in range(n):
        for j in range(i + 1, n):
            dr = positions[i] - positions[j]

            # Minimum image convention
            for k in range(3):
                while dr[k] > half_box:
                    dr[k] -= box_size
                while dr[k] < -half_box:
                    dr[k] += box_size

            distances[idx] = np.sqrt(np.dot(dr, dr))
            idx += 1

    return distances


# ============================================================================
# VELOCITY DISTRIBUTION
# ============================================================================

@njit(cache=True)
def compute_speeds(
    velocities: np.ndarray
) -> np.ndarray:
    """
    Compute speeds (magnitudes of velocity vectors).

    Args:
        velocities: Array of shape (N, 3)

    Returns:
        speeds: Array of length N
    """
    n = velocities.shape[0]
    speeds = np.empty(n, dtype=np.float64)

    for i in range(n):
        v_sq = (velocities[i, 0]**2 +
                velocities[i, 1]**2 +
                velocities[i, 2]**2)
        speeds[i] = np.sqrt(v_sq)

    return speeds


@njit(cache=True)
def maxwell_boltzmann_pdf(
    speeds: np.ndarray,
    temperature: float
) -> np.ndarray:
    """
    Compute Maxwell-Boltzmann speed distribution PDF.
    For 3D: f(v) = 4*pi*(m/2*pi*k*T)^(3/2) * v^2 * exp(-m*v^2/2*k*T)
    In reduced units (m=1, k=1): f(v) = 4*pi/sqrt(2*pi*T) * v^2 * exp(-v^2/2*T)

    Args:
        speeds: Array of speed values
        temperature: System temperature

    Returns:
        pdf: Probability density at each speed
    """
    n = len(speeds)
    pdf = np.empty(n, dtype=np.float64)

    if temperature < 1e-14:
        return pdf

    prefactor = 4.0 * np.pi / np.sqrt(2.0 * np.pi * temperature)

    for i in range(n):
        v = speeds[i]
        pdf[i] = prefactor * v * v * np.exp(-v * v / (2.0 * temperature))

    return pdf


# ============================================================================
# VALIDATION
# ============================================================================

def validate_energy_conservation(
    initial_energy: float,
    current_energy: float,
    tolerance: float = 1e-6
) -> Tuple[bool, float]:
    """
    Check if energy is conserved within tolerance.

    Args:
        initial_energy: Energy at start of simulation
        current_energy: Current energy
        tolerance: Relative tolerance (e.g., 1e-6 = 0.0001%)

    Returns:
        (is_conserved, relative_drift)
    """
    if initial_energy < 1e-14:
        return True, 0.0

    relative_drift = abs(current_energy - initial_energy) / initial_energy
    is_conserved = relative_drift < tolerance

    return is_conserved, relative_drift


if __name__ == "__main__":
    # Quick tests
    print("Testing core physics functions...")

    # Test collision time computation
    r1 = np.array([0.0, 0.0, 0.0])
    r2 = np.array([2.0, 0.0, 0.0])
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([-1.0, 0.0, 0.0])

    t, collides = compute_pair_collision_time(r1, r2, v1, v2, diameter=1.0)
    print(f"Collision time (head-on): t={t:.6f}, collides={collides}")
    # Should be t = 0.5 (spheres at x=0 and x=2, diameter=1, closing speed=2)

    # Test energy calculation
    vels = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    ke = compute_kinetic_energy(vels)
    T = compute_temperature(vels)
    print(f"KE: {ke:.6f}, T: {T:.6f}")

    print("Core physics tests complete!")
