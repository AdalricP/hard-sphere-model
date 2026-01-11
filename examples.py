"""
Interactive examples for testing the hard sphere physics engine.
Run with: python -i examples.py
"""

import sys
sys.path.insert(0, '.')

import numpy as np
import matplotlib.pyplot as plt
from core.events import EventDrivenSimulation, BoundaryCondition


def example_periodic_gas():
    """Simulate a dilute gas with periodic boundaries."""
    print("\n=== Example: Periodic Gas ===")

    sim = EventDrivenSimulation(
        n_particles=100,
        density=0.2,  # Low density = gas
        temperature=1.0,
        boundary=BoundaryCondition.PERIODIC,
        seed=42
    )

    sim.initialize_random_gas()

    print(f"Box size: {sim.box_size:.3f}")
    print(f"Initial T: {sim.get_temperature():.3f}")
    print(f"Initial E: {sim.get_state()['energy']:.3f}")

    print("\nRunning 1000 events...")
    sim.run_events(1000)

    obs = sim.get_observables()
    print(f"After 1000 events:")
    print(f"  Time: {sim.calendar.current_time:.3f}")
    print(f"  T: {sim.get_temperature():.3f}")
    print(f"  E: {sim.get_state()['energy']:.3f}")
    print(f"  Energy drift: {abs(obs['energy'][-1] - obs['energy'][0]) / obs['energy'][0]:.2e}")
    print(f"  MSD: {obs['msd'][-1]:.3f}")

    return sim, obs


def example_hard_wall_gas():
    """Simulate a gas in a box with hard walls."""
    print("\n=== Example: Hard Wall Gas ===")

    sim = EventDrivenSimulation(
        n_particles=100,
        density=0.2,
        temperature=1.0,
        boundary=BoundaryCondition.HARD_WALL,
        seed=42
    )

    sim.initialize_random_gas()

    print(f"Box size: {sim.box_size:.3f}")
    print(f"Initial T: {sim.get_temperature():.3f}")

    print("\nRunning 500 events...")
    sim.run_events(500)

    obs = sim.get_observables()
    print(f"After 500 events:")
    print(f"  Time: {sim.calendar.current_time:.3f}")
    print(f"  Particles in bounds: ", end="")
    radius = sim.diameter / 2
    in_bounds = np.all((sim.positions >= radius) & (sim.positions <= sim.box_size - radius))
    print("✓" if in_bounds else "✗")

    return sim, obs


def example_crystal_melting():
    """Start from an FCC crystal and watch it melt."""
    print("\n=== Example: Crystal Melting ===")

    sim = EventDrivenSimulation(
        n_particles=108,
        density=0.5,
        temperature=2.0,  # High T to cause melting
        boundary=BoundaryCondition.PERIODIC,
        seed=42
    )

    sim.initialize_fcc_lattice()

    print(f"Initial state: FCC crystal at T={sim.temperature}")
    print(f"Box size: {sim.box_size:.3f}")

    print("\nRunning 2000 events...")
    sim.run_events(2000)

    obs = sim.get_observables()
    print(f"After 2000 events:")
    print(f"  Time: {sim.calendar.current_time:.3f}")
    print(f"  T: {sim.get_temperature():.3f}")
    print(f"  MSD: {obs['msd'][-1]:.3f} (crystal would have MSD ≈ 0)")

    return sim, obs


def example_velocity_distribution():
    """Check Maxwell-Boltzmann velocity distribution."""
    print("\n=== Example: Velocity Distribution ===")

    sim = EventDrivenSimulation(
        n_particles=500,
        density=0.2,
        temperature=1.0,
        boundary=BoundaryCondition.PERIODIC,
        seed=42
    )

    sim.initialize_random_gas()

    # Run to equilibrate
    sim.run_events(1000)

    # Get speeds
    speeds = np.sqrt(np.sum(sim.velocities**2, axis=1))

    print(f"Mean speed: {np.mean(speeds):.3f}")
    print(f"Theoretical mean speed (Maxwell-Boltzmann): {np.sqrt(8/np.pi) * np.sqrt(sim.temperature):.3f}")
    print(f"RMS speed: {np.sqrt(np.mean(speeds**2)):.3f}")
    print(f"Theoretical RMS: {np.sqrt(3) * np.sqrt(sim.temperature):.3f}")

    return sim, speeds


def example_diffusion():
    """Measure diffusion coefficient from MSD."""
    print("\n=== Example: Diffusion ===")

    sim = EventDrivenSimulation(
        n_particles=200,
        density=0.15,  # Low density for faster diffusion
        temperature=1.0,
        boundary=BoundaryCondition.PERIODIC,
        seed=42
    )

    sim.initialize_random_gas()

    print("Running 5000 events for MSD measurement...")
    sim.run_events(5000)

    obs = sim.get_observables()

    # Get diffusion coefficient from slope of MSD vs time (at long times)
    # For 3D: MSD = 6*D*t, so D = MSD / (6*t)
    final_msd = obs['msd'][-1]
    final_time = obs['time'][-1]
    D_estimate = final_msd / (6 * final_time)

    print(f"Final MSD: {final_msd:.3f}")
    print(f"Final time: {final_time:.3f}")
    print(f"Estimated D: {D_estimate:.3f}")

    return sim, obs


def plot_observables(sim):
    """Plot observables from the simulation."""
    import matplotlib.pyplot as plt

    obs = sim.get_observables()

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # Energy vs time
    axes[0, 0].plot(obs['time'], obs['energy'])
    axes[0, 0].set_xlabel('Time')
    axes[0, 0].set_ylabel('Kinetic Energy')
    axes[0, 0].set_title('Energy Conservation')

    # Temperature vs time
    axes[0, 1].plot(obs['time'], obs['temperature'])
    axes[0, 1].set_xlabel('Time')
    axes[0, 1].set_ylabel('Temperature')
    axes[0, 1].set_title('Temperature')

    # MSD vs time
    axes[1, 0].plot(obs['time'], obs['msd'])
    axes[1, 0].set_xlabel('Time')
    axes[1, 0].set_ylabel('MSD')
    axes[1, 0].set_title('Mean Squared Displacement')

    # Speed distribution
    speeds = np.sqrt(np.sum(sim.velocities**2, axis=1))
    axes[1, 1].hist(speeds, bins=30, density=True, alpha=0.7, label='Simulation')
    axes[1, 1].set_xlabel('Speed')
    axes[1, 1].set_ylabel('Probability')
    axes[1, 1].set_title('Speed Distribution')

    plt.tight_layout()
    plt.savefig('observables.png', dpi=100)
    print("\nPlot saved to observables.png")
    plt.show()


# Run an example when script is executed
if __name__ == "__main__":
    print("Hard Sphere MD - Example Scripts")
    print("=" * 50)

    # Run a simple example
    sim, obs = example_periodic_gas()

    print("\n" + "=" * 50)
    print("Examples available:")
    print("  example_periodic_gas()")
    print("  example_hard_wall_gas()")
    print("  example_crystal_melting()")
    print("  example_velocity_distribution()")
    print("  example_diffusion()")
    print("  plot_observables(sim)")
    print("\nTry: plot_observables(sim)")
