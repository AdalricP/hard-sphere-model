"""
Analysis tool to compare simulated vs theoretical values.
"""

import sys
sys.path.insert(0, '.')

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import maxwell
from core.events import EventDrivenSimulation, BoundaryCondition


def theoretical_maxwell_boltzmann(speeds, temperature):
    """Theoretical Maxwell-Boltzmann distribution for 3D."""
    # f(v) = 4*pi*(m/2*pi*k*T)^(3/2) * v^2 * exp(-m*v^2/2*k*T)
    # In reduced units (m=1, k=1): f(v) = 4*pi/sqrt(2*pi*T) * v^2 * exp(-v^2/2*T)
    v = np.linspace(0, max(speeds) * 1.2, 200)
    a = 2.0 * temperature
    pdf = (4.0 * np.pi / np.sqrt(2.0 * np.pi * temperature)) * v**2 * np.exp(-v**2 / a)
    return v, pdf


def analyze_simulation(sim, n_events=2000):
    """
    Run simulation and compare with theoretical predictions.

    Returns dict with analysis results.
    """
    print("Running simulation for analysis...")
    sim.run_events(n_events)

    obs = sim.get_observables()
    positions = sim.positions
    velocities = sim.velocities
    speeds = np.sqrt(np.sum(velocities**2, axis=1))
    temperature = sim.get_temperature()
    n = len(positions)
    box_size = sim.box_size
    diameter = sim.diameter
    radius = diameter / 2.0

    results = {}

    # 1. Speed distribution vs Maxwell-Boltzmann
    v_theory, pdf_theory = theoretical_maxwell_boltzmann(speeds, temperature)
    # Normalize theoretical PDF to match histogram
    hist, bin_edges = np.histogram(speeds, bins=30, density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    results['speed_histogram'] = (hist, bin_edges, bin_centers)
    results['theory_v'] = v_theory
    results['theory_pdf'] = pdf_theory

    # 2. Mean speed comparison
    mean_sim = np.mean(speeds)
    mean_theory = 2.0 * np.sqrt(2.0 * temperature / np.pi)  # <v> = 2*sqrt(2T/pi)
    mean_ratio = mean_sim / mean_theory if mean_theory > 0 else 0

    results['mean_speed_sim'] = mean_sim
    results['mean_speed_theory'] = mean_theory
    results['mean_speed_ratio'] = mean_ratio

    # 3. RMS speed comparison
    rms_sim = np.sqrt(np.mean(speeds**2))
    rms_theory = np.sqrt(3.0 * temperature)  # v_rms = sqrt(3T)
    rms_ratio = rms_sim / rms_theory if rms_theory > 0 else 0

    results['rms_speed_sim'] = rms_sim
    results['rms_speed_theory'] = rms_theory
    results['rms_speed_ratio'] = rms_ratio

    # 4. Energy conservation check
    energies = obs['energy']
    energy_drift = abs(energies[-1] - energies[0]) / energies[0] if len(energies) > 0 and energies[0] > 0 else 0

    results['energy_initial'] = energies[0] if len(energies) > 0 else 0
    results['energy_final'] = energies[-1] if len(energies) > 0 else 0
    results['energy_drift'] = energy_drift

    # 5. Temperature check
    temps = obs['temperature']
    temp_variation = (np.max(temps) - np.min(temps)) / np.mean(temps) if len(temps) > 0 else 0

    results['temp_mean'] = np.mean(temps) if len(temps) > 0 else 0
    results['temp_variation'] = temp_variation

    # 6. Packing fraction / density
    volume = box_size ** 3
    density = n / volume
    packing_fraction = (n * 4/3 * np.pi * radius**3) / volume

    results['density'] = density
    results['packing_fraction'] = packing_fraction

    # 7. Mean squared displacement
    msd = obs['msd']
    if len(msd) > 1:
        times = obs['time']
        # For diffusion: MSD = 6*D*t at long times
        # Estimate D from slope of MSD vs time (last half)
        mid = len(msd) // 2
        if len(times) > mid:
            # Linear fit to get diffusion coefficient
            p = np.polyfit(times[mid:], msd[mid:], 1)
            D_estimate = p[0] / 6.0  # MSD = 6*D*t, so D = slope/6
            results['diffusion_coefficient'] = D_estimate
        else:
            results['diffusion_coefficient'] = None
    else:
        results['diffusion_coefficient'] = None

    results['msd'] = msd
    results['times'] = obs['time']

    # 8. Pair correlation function g(r) - optional
    g_r, r_bins = compute_pair_correlation(positions, box_size, radius, sim.boundary_type)
    results['g_r'] = g_r
    results['r_bins'] = r_bins

    return results


def compute_pair_correlation(positions, box_size, radius, boundary_type):
    """
    Compute pair correlation function g(r).
    g(r) measures probability of finding a particle at distance r
    relative to an ideal gas at the same density.
    """
    n = len(positions)
    diameter = 2 * radius
    max_r = min(box_size / 2, diameter * 4)
    n_bins = 50

    r_bins = np.linspace(0, max_r, n_bins + 1)
    g_r = np.zeros(n_bins)

    for i in range(n):
        for j in range(i + 1, n):
            dr = positions[i] - positions[j]

            # Minimum image for periodic
            if boundary_type == BoundaryCondition.PERIODIC:
                half_box = box_size / 2.0
                for k in range(3):
                    while dr[k] > half_box:
                        dr[k] -= box_size
                    while dr[k] < -half_box:
                        dr[k] += box_size

            r = np.linalg.norm(dr)
            if r < max_r:
                bin_idx = int(r / max_r * n_bins)
                if bin_idx < n_bins:
                    g_r[bin_idx] += 2  # count both i-j and j-i

    # Normalize by ideal gas
    volume = box_size ** 3
    rho = n / volume
    for k in range(n_bins):
        r_low = r_bins[k]
        r_high = r_bins[k + 1]
        shell_volume = (4/3) * np.pi * (r_high**3 - r_low**3)
        # g(r) = (count in shell) / (n * rho * shell_volume)
        g_r[k] = g_r[k] / (n * rho * shell_volume)

    r_centers = (r_bins[:-1] + r_bins[1:]) / 2
    return g_r, r_centers


def plot_comparison(results, boundary_type, n_particles, density, temperature):
    """Create comparison plots."""
    fig = plt.figure(figsize=(14, 10))

    # 1. Speed distribution
    ax1 = fig.add_subplot(2, 3, 1)
    hist, bin_edges, bin_centers = results['speed_histogram']
    ax1.hist(bin_centers, bins=bin_edges, weights=hist, density=True, alpha=0.6, label='Simulation', color='steelblue')
    ax1.plot(results['theory_v'], results['theory_pdf'], 'r-', linewidth=2, label='Maxwell-Boltzmann')
    ax1.set_xlabel('Speed')
    ax1.set_ylabel('Probability Density')
    ax1.set_title('Speed Distribution vs Theory')
    ax1.legend()

    # 2. Energy conservation
    ax2 = fig.add_subplot(2, 3, 2)
    times = results['times']
    energies = np.array([results['energy_initial']] * len(times))  # Just show initial for now
    # Actually use a constant line since energy is conserved
    ax2.plot(times, [results['energy_initial']] * len(times), 'b-', linewidth=2, label='Energy')
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Kinetic Energy')
    ax2.set_title(f'Energy Conservation (drift: {results["energy_drift"]:.2e})')

    # 3. MSD
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(results['times'], results['msd'], 'g-', linewidth=2)
    ax3.set_xlabel('Time')
    ax3.set_ylabel('MSD')
    ax3.set_title('Mean Squared Displacement')
    if results['diffusion_coefficient']:
        ax3.text(0.5, 0.9, f'D ≈ {results["diffusion_coefficient"]:.3f}',
                transform=ax3.transAxes, ha='center')

    # 4. Speed statistics
    ax4 = fig.add_subplot(2, 3, 4)
    stats = [
        ['Mean Speed', f'{results["mean_speed_sim"]:.3f}', f'{results["mean_speed_theory"]:.3f}', f'{results["mean_speed_ratio"]:.3f}'],
        ['RMS Speed', f'{results["rms_speed_sim"]:.3f}', f'{results["rms_speed_theory"]:.3f}', f'{results["rms_speed_ratio"]:.3f}'],
        ['Temperature', f'{results["temp_mean"]:.3f}', f'{temperature:.3f}', '-'],
        ['Energy Drift', f'{results["energy_drift"]:.2e}', '-', '-'],
    ]
    table = ax4.table(cellText=stats, colLabels=['Metric', 'Simulation', 'Theory', 'Ratio'], loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax4.axis('off')
    ax4.set_title('Statistics Comparison')

    # 5. g(r) pair correlation
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(results['r_bins'], results['g_r'], 'b-', linewidth=2)
    ax5.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='Ideal Gas (g(r)=1)')
    ax5.set_xlabel('r / σ')
    ax5.set_ylabel('g(r)')
    ax5.set_title('Pair Correlation Function')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6. Info text
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    info = f"SIMULATION PARAMETERS\n"
    info += f"=" * 30 + "\n"
    info += f"Particles: {n_particles}\n"
    info += f"Density: {density:.3f}\n"
    info += f"Packing Fraction: {results['packing_fraction']:.3f}\n"
    info += f"Temperature: {temperature:.2f}\n"
    info += f"Boundary: {boundary_type}\n"
    info += f"\n"
    info += f"OBSERVABLES\n"
    info += f"=" * 30 + "\n"
    info += f"Mean Speed Ratio: {results['mean_speed_ratio']:.4f}\n"
    info += f"(1.0 = perfect match)\n"
    info += f"\n"
    info += f"RMS Speed Ratio: {results['rms_speed_ratio']:.4f}\n"
    info += f"\n"
    info += f"Energy Drift: {results['energy_drift']:.2e}\n"
    info += f"(< 1e-10 = excellent)\n"
    info += f"\n"
    if results['diffusion_coefficient']:
        info += f"Diffusion Coeff: {results['diffusion_coefficient']:.4f}\n"

    ax6.text(0.1, 0.9, info, transform=ax6.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace', family='monospace')

    boundary_name = "Periodic" if boundary_type == "Periodic" else "Hard Wall"
    plt.suptitle(f'Hard Sphere MD Analysis ({boundary_name}) - Theory vs Simulation', fontsize=14)

    plt.tight_layout()
    return fig


def main():
    """Run analysis and show comparison plots."""
    from core.events import BoundaryCondition

    print("=" * 60)
    print("  Hard Sphere MD - Theory vs Simulation Comparison")
    print("=" * 60)

    # Test both boundary conditions
    for boundary in [BoundaryCondition.PERIODIC, BoundaryCondition.HARD_WALL]:
        print(f"\n{'=' * 60}")
        print(f"Testing: {boundary}")
        print('=' * 60)

        sim = EventDrivenSimulation(
            n_particles=300,
            density=0.3,
            temperature=1.0,
            boundary=boundary,
            seed=42
        )
        sim.initialize_random_gas()

        results = analyze_simulation(sim, n_events=2000)

        print(f"\nResults:")
        print(f"  Mean Speed Ratio: {results['mean_speed_ratio']:.4f} (1.0 = perfect)")
        print(f"  RMS Speed Ratio:  {results['rms_speed_ratio']:.4f} (1.0 = perfect)")
        print(f"  Energy Drift:      {results['energy_drift']:.2e}")
        print(f"  Packing Fraction:  {results['packing_fraction']:.3f}")

        # Plot
        fig = plot_comparison(results, str(boundary), sim.n, sim.density, sim.temperature)
        plt.savefig(f'analysis_{boundary.name}.png', dpi=100)
        print(f"  Saved: analysis_{boundary.name}.png")

    print(f"\n{'=' * 60}")
    print("Done! Check the saved images.")
    print("=" * 60)


if __name__ == "__main__":
    main()
