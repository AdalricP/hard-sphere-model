"""
Comprehensive tests for the hard sphere physics engine.
Tests energy conservation, boundary conditions, and collision dynamics.
"""

import sys
sys.path.insert(0, '.')

import numpy as np
import pickle
from core.physics import *
from core.events import EventDrivenSimulation, BoundaryCondition


def test_elastic_collision_energy():
    """Test that elastic collisions conserve energy."""
    print("Testing elastic collision energy conservation...")

    # Head-on collision
    r1 = np.array([0.0, 0.0, 0.0])
    r2 = np.array([1.5, 0.0, 0.0])  # distance = 1.5, diameter = 1.0
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([-1.0, 0.0, 0.0])

    ke_initial = 0.5 * np.dot(v1, v1) + 0.5 * np.dot(v2, v2)

    v1_new, v2_new = resolve_elastic_collision(v1, v2, r1, r2)

    ke_final = 0.5 * np.dot(v1_new, v1_new) + 0.5 * np.dot(v2_new, v2_new)

    assert abs(ke_final - ke_initial) < 1e-14, f"Energy not conserved: {ke_initial} -> {ke_final}"
    assert np.allclose(v1_new, -v1), f"Expected velocity reversal: {v1} -> {v1_new}"
    assert np.allclose(v2_new, -v2), f"Expected velocity reversal: {v2} -> {v2_new}"

    print("  ✓ Energy conserved in head-on collision")

    # Glancing collision
    r1 = np.array([0.0, 0.0, 0.0])
    r2 = np.array([1.2, 0.5, 0.0])
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 0.0, 0.0])

    ke_initial = 0.5 * np.dot(v1, v1) + 0.5 * np.dot(v2, v2)

    v1_new, v2_new = resolve_elastic_collision(v1, v2, r1, r2)

    ke_final = 0.5 * np.dot(v1_new, v1_new) + 0.5 * np.dot(v2_new, v2_new)

    assert abs(ke_final - ke_initial) < 1e-14, f"Energy not conserved: {ke_initial} -> {ke_final}"

    # Check momentum conservation
    p_initial = v1 + v2
    p_final = v1_new + v2_new
    assert np.allclose(p_initial, p_final), f"Momentum not conserved: {p_initial} -> {p_final}"

    print("  ✓ Energy and momentum conserved in glancing collision")


def test_collision_time_calculation():
    """Test collision time calculations."""
    print("\nTesting collision time calculation...")

    # Head-on collision
    r1 = np.array([0.0, 0.0, 0.0])
    r2 = np.array([2.0, 0.0, 0.0])
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([-1.0, 0.0, 0.0])

    t, collides = compute_pair_collision_time(r1, r2, v1, v2, diameter=1.0)

    # Distance = 2, diameter = 1, so gap = 1
    # Closing speed = 2, so collision at t = 0.5
    assert collides, "Spheres should collide"
    assert abs(t - 0.5) < 1e-10, f"Expected t=0.5, got t={t}"

    print("  ✓ Head-on collision time correct")

    # Parallel motion (no collision)
    r1 = np.array([0.0, 0.0, 0.0])
    r2 = np.array([2.0, 0.0, 0.0])
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([1.0, 0.0, 0.0])

    t, collides = compute_pair_collision_time(r1, r2, v1, v2, diameter=1.0)

    assert not collides, "Parallel spheres should not collide"

    print("  ✓ Parallel motion correctly identified")


def test_wall_collision():
    """Test wall collision calculations."""
    print("\nTesting wall collisions...")

    box_size = 10.0
    radius = 0.5

    # Particle moving toward upper wall
    r = np.array([5.0, 5.0, 5.0])
    v = np.array([0.0, 0.0, 2.0])

    t, axis = compute_wall_collision_time(r, v, box_size, radius)

    # Distance to wall: 10 - 0.5 - 5 = 4.5
    # Speed: 2, so t = 4.5 / 2 = 2.25
    assert abs(t - 2.25) < 1e-10, f"Expected t=2.25, got t={t}"
    assert axis == 2, f"Expected wall axis 2 (z), got {axis}"

    # After collision, z-velocity should reverse
    v_new = resolve_wall_collision(v, axis)
    assert np.allclose(v_new, [0.0, 0.0, -2.0]), f"Expected velocity reversal, got {v_new}"

    print("  ✓ Wall collision time correct")
    print("  ✓ Wall reflection correct")


def test_periodic_boundaries():
    """Test periodic boundary conditions."""
    print("\nTesting periodic boundaries...")

    box_size = 10.0

    # Test position wrapping
    r = np.array([12.0, -3.0, 5.0])
    r_wrapped = wrap_position(r, box_size)

    expected = np.array([2.0, 7.0, 5.0])
    assert np.allclose(r_wrapped, expected), f"Expected {expected}, got {r_wrapped}"

    print("  ✓ Position wrapping correct")

    # Test minimum image
    r1 = np.array([1.0, 5.0, 5.0])
    r2 = np.array([9.0, 5.0, 5.0])
    r12 = r1 - r2
    r12_folded = apply_minimum_image(r12, box_size)

    # Without minimum image: [-8, 0, 0]
    # With minimum image: [2, 0, 0] (shorter through periodic boundary)
    expected = np.array([2.0, 0.0, 0.0])
    assert np.allclose(r12_folded, expected), f"Expected {expected}, got {r12_folded}"

    print("  ✓ Minimum image convention correct")


def test_energy_conservation_simulation():
    """Test energy conservation in a full simulation."""
    print("\nTesting energy conservation in simulation...")

    sim = EventDrivenSimulation(
        n_particles=100,
        density=0.2,
        temperature=1.0,
        boundary=BoundaryCondition.PERIODIC,
        seed=42
    )

    sim.initialize_random_gas()

    initial_energy = sim.get_state()['energy']

    # Run 1000 events
    sim.run_events(1000)

    final_energy = sim.get_state()['energy']

    relative_drift = abs(final_energy - initial_energy) / initial_energy

    print(f"  Initial energy: {initial_energy:.6f}")
    print(f"  Final energy: {final_energy:.6f}")
    print(f"  Relative drift: {relative_drift:.2e}")

    assert relative_drift < 1e-10, f"Energy drift too large: {relative_drift}"

    print("  ✓ Energy conserved to machine precision")


def test_hard_wall_simulation():
    """Test simulation with hard wall boundaries."""
    print("\nTesting hard wall boundary simulation...")

    sim = EventDrivenSimulation(
        n_particles=50,
        density=0.1,
        temperature=1.0,
        boundary=BoundaryCondition.HARD_WALL,
        seed=42
    )

    sim.initialize_random_gas()

    initial_energy = sim.get_state()['energy']

    # Run 500 events
    sim.run_events(500)

    final_energy = sim.get_state()['energy']

    relative_drift = abs(final_energy - initial_energy) / initial_energy

    print(f"  Initial energy: {initial_energy:.6f}")
    print(f"  Final energy: {final_energy:.6f}")
    print(f"  Relative drift: {relative_drift:.2e}")

    assert relative_drift < 1e-10, f"Energy drift too large: {relative_drift}"

    # Check that particles stayed in bounds
    positions = sim.positions
    radius = sim.diameter / 2.0

    assert np.all(positions >= radius), "Particles outside lower bounds"
    assert np.all(positions <= sim.box_size - radius), "Particles outside upper bounds"

    print("  ✓ Energy conserved with hard walls")
    print("  ✓ Particles stayed in bounds")


def test_fcc_initialization():
    """Test FCC lattice initialization."""
    print("\nTesting FCC lattice initialization...")

    sim = EventDrivenSimulation(
        n_particles=108,  # Multiple of 4 for FCC
        density=0.5,
        temperature=0.1,
        boundary=BoundaryCondition.PERIODIC,
        seed=42
    )

    sim.initialize_fcc_lattice()

    # Check that particles are placed (allow positions at 0 for periodic BC)
    assert np.all(sim.positions >= 0), "Particles not placed correctly"
    assert np.all(sim.positions < sim.box_size), "Particles outside box"

    # Run a few events to make sure it doesn't crash
    sim.run_events(100)

    print("  ✓ FCC initialization successful")


def test_msd_tracking():
    """Test mean squared displacement tracking."""
    print("\nTesting MSD tracking...")

    sim = EventDrivenSimulation(
        n_particles=50,
        density=0.1,
        temperature=1.0,
        boundary=BoundaryCondition.PERIODIC,
        seed=42
    )

    sim.initialize_random_gas()

    # Run some events
    sim.run_events(500)

    observables = sim.get_observables()

    # MSD should generally increase (particles diffuse)
    assert len(observables['msd']) > 0, "No MSD data recorded"
    assert observables['msd'][-1] >= 0, "MSD should be non-negative"

    print(f"  Final MSD: {observables['msd'][-1]:.6f}")
    print("  ✓ MSD tracking working")


def test_observables():
    """Test observable recording."""
    print("\nTesting observable recording...")

    sim = EventDrivenSimulation(
        n_particles=50,
        density=0.1,
        temperature=1.0,
        boundary=BoundaryCondition.PERIODIC,
        seed=42
    )

    sim.initialize_random_gas()

    sim.run_events(200)

    obs = sim.get_observables()

    assert len(obs['time']) > 0, "No time data"
    assert len(obs['energy']) > 0, "No energy data"
    assert len(obs['temperature']) > 0, "No temperature data"
    assert len(obs['msd']) > 0, "No MSD data"

    # Check that all arrays have the same length
    n = len(obs['time'])
    assert len(obs['energy']) == n, "Energy data length mismatch"
    assert len(obs['temperature']) == n, "Temperature data length mismatch"
    assert len(obs['msd']) == n, "MSD data length mismatch"

    print(f"  Recorded {n} data points")
    print("  ✓ All observables recorded correctly")


def run_all_tests():
    """Run all physics tests."""
    print("=" * 50)
    print("HARD SPHERE PHYSICS ENGINE TEST SUITE")
    print("=" * 50)

    try:
        test_elastic_collision_energy()
        test_collision_time_calculation()
        test_wall_collision()
        test_periodic_boundaries()
        test_energy_conservation_simulation()
        test_hard_wall_simulation()
        test_fcc_initialization()
        test_msd_tracking()
        test_observables()

        print("\n" + "=" * 50)
        print("ALL TESTS PASSED ✓")
        print("=" * 50)
        return True

    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        return False
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
