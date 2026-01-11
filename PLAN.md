# 3D Hard Sphere Molecular Dynamics Simulation
## Wolfram Winter School 2026 - Project Plan

---

## 1. PROJECT OVERVIEW

### Purpose
Build an interactive, event-driven 3D hard sphere molecular dynamics simulation for educational visualization and research exploration. The simulation will demonstrate fundamental statistical mechanics phenomena including collision dynamics, thermodynamics, phase transitions, and transport properties.

### Key Features
- **Event-driven MD** with exact collision times (no time-stepping artifacts)
- **3D visualization** with real-time animation
- **Interactive controls** via on-screen sliders/buttons
- **Multiple observables**: velocity distributions, mean squared displacement, energy conservation
- **Dual boundary modes**: periodic and hard walls (switchable at runtime)
- **Trajectory export** to pickle for post-analysis

---

## 2. TECHNICAL ARCHITECTURE

### Technology Stack
| Component | Choice | Rationale |
|-----------|--------|-----------|
| Language | Python 3.10+ | Scientific standard, rich ecosystem |
| JIT Compilation | Numba | Fast (10-100x speedup), CPU-only, easy to use |
| Visualization | VPython + Matplotlib | VPython for smooth 3D animation, Matplotlib for plots |
| Data Storage | Pickle | Simple trajectory export, Python-native |
| UI Controls | VPython widgets | Built-in sliders/buttons, integrates with 3D view |

### Performance Targets
- **Maximum particles**: ~2000-5000 (depends on density, collision rate)
- **Collision handling**: O(N) per collision using neighbor lists / spatial partitioning
- **Real-time visualization**: Sub-second per collision for N < 1000

---

## 3. PHYSICS IMPLEMENTATION

### Event-Driven Algorithm
The classic event-driven MD approach:

1. **Initialization**
   - Place N spheres of diameter σ in volume V
   - Assign random velocities from Maxwell-Boltzmann at temperature T
   - Compute all pair collision times and wall collision times

2. **Main Loop**
   ```
   while t < t_max:
       1. Pop earliest collision from priority queue
       2. Advance system to collision time
       3. Update velocities of colliding pair (elastic collision)
       4. Recompute collision times for affected particles only
       5. Update observables
       6. Update visualization
   ```

3. **Collision Mechanics**
   - **Pair collision**: Elastic hard sphere scattering
     ```
     v1' = v1 - (dot(v1-v2, r1-r2) / |r1-r2|²) * (r1-r2)
     v2' = v2 - (dot(v2-v1, r2-r1) / |r2-r1|²) * (r2-r1)
     ```
   - **Wall collision**: Velocity component reversal
   - **Periodic**: Position wrap, velocity unchanged

### Initial Conditions
| Mode | Description |
|------|-------------|
| Random gas | Uniform random positions, reject overlaps |
| Lattice | FCC crystal arrangement (melting studies) |
| Thermalized | Velocities rescaled to target T |

### Observables (Real-time + Export)
- **Velocity distribution**: Histogram vs Maxwell-Boltzmann theory
- **Mean squared displacement**: MSD(t) = ⟨|r(t) - r(0)|²⟩ for diffusion
- **Energy conservation**: KE tracking, drift monitoring
- **Pair correlation function** (optional, g(r))

---

## 4. VISUALIZATION & USER INTERFACE

### Main 3D View (VPython)
- Real-time sphere rendering
- Color coding by speed or cluster
- Trajectory trails (optional, configurable length)
- Box boundary visualization (solid vs periodic indicator)

### Analysis Plots (Matplotlib, updating live)
- Velocity histogram overlayed with theoretical curve
- MSD vs time (log-log plot)
- Total energy vs time (conservation check)

### Interactive Controls
| Control | Type | Range/Options |
|---------|------|---------------|
| Number of particles | Slider | 100 - 2000 |
| Density / Packing fraction | Slider | 0.1 - 0.5 |
| Temperature | Slider | 0.1 - 10.0 |
| Boundary condition | Button | Periodic / Hard wall |
| Initial state | Button | Random gas / Lattice |
| Pause/Resume | Button | Toggle |
| Step | Button | Advance one collision |
| Reset | Button | Restart with current params |
| Save trajectory | Button | Export to pickle |
| Show trails | Checkbox | On/Off |

---

## 5. DEVELOPMENT PHASES

### Phase 1: Core Physics Engine (Days 1-2)
- [ ] Event-driven collision logic with Numba optimization
- [ ] Priority queue (heapq) for collision scheduling
- [ ] Pair collision detection and response
- [ ] Periodic boundary conditions
- [ ] Hard wall boundary conditions
- [ ] Energy conservation validation

### Phase 2: Initial Conditions & Data Structures (Day 2)
- [ ] Random placement with overlap rejection
- [ ] FCC lattice initialization
- [ ] Velocity thermalization (Maxwell-Boltzmann)
- [ ] Spatial partitioning (cell list) for O(1) neighbor lookups

### Phase 3: Observables Computation (Day 3)
- [ ] Velocity histogram binning
- [ ] MSD tracking (handle periodic wrapping)
- [ ] Energy tracking and drift detection
- [ ] Efficient incremental updates

### Phase 4: Visualization (Days 3-4)
- [ ] VPython 3D sphere rendering
- [ ] Real-time animation loop
- [ ] Matplotlib figure integration
- [ ] Color mapping by speed
- [ ] Optional trajectory trails

### Phase 5: User Interface (Days 4-5)
- [ ] VPython widgets (sliders, buttons)
- [ ] Parameter change handlers
- [ ] Pause/step/reset logic
- [ ] Boundary mode switching
- [ ] State persistence for parameter changes

### Phase 6: Data Export & Polish (Day 5)
- [ ] Pickle trajectory format design
- [ ] Export functionality
- [ ] Code documentation
- [ ] Example analysis scripts
- [ ] Performance profiling/optimization

### Phase 7: Exploration & Experiments (Ongoing)
- [ ] Melting crystal → fluid
- [ ] High-density glass formation
- [ ] Low-density gas kinetics
- [ ] Energy conservation tests at various densities
- [ ] Diffusion coefficient extraction from MSD

---

## 6. PROJECT STRUCTURE

```
hard_sphere_model/
├── core/
│   ├── __init__.py
│   ├── physics.py          # Numba-compiled collision logic
│   ├── events.py           # Priority queue, collision scheduling
│   └── observables.py      # MSD, velocity dist, energy tracking
├── viz/
│   ├── __init__.py
│   ├── scene.py            # VPython 3D visualization
│   └── plots.py            # Matplotlib real-time plots
├── ui/
│   ├── __init__.py
│   └── controls.py         # Sliders, buttons, event handlers
├── utils/
│   ├── __init__.py
│   ├── init_conditions.py  # Random, lattice placement
│   └── io.py               # Pickle export/import
├── main.py                 # Entry point, main loop
├── plan.md                 # This file
└── README.md               # Usage instructions
```

---

## 7. PHYSICS TO EXPLORE (Winter School)

### Immediate Wins
1. **Energy conservation**: Verify E = constant at various densities
2. **Velocity distribution**: Histogram should match Maxwell-Boltzmann
3. **Gas diffusion**: Linear MSD at low density, extract D

### Phase Behavior
4. **Melting**: Start from FCC lattice, increase T, watch crystal melt
5. **Freezing**: Start from random, compress, observe nucleation
6. **Glass**: Rapid quench from high T, observe arrested dynamics

### Advanced (if time permits)
7. **Collision cascades**: Perturb one particle in crystal, watch energy spread
8. **Structure factor**: S(k) calculation for crystalline vs liquid
9. **Virial coefficients**: Pressure from momentum transfer

---

## 8. REFERENCE NOTES

### Key Equations
- **Collision time** for pair (i,j): `t_coll = (-(r_ij · v_ij) - sqrt((r_ij·v_ij)² - v_ij²·(r_ij² - σ²))) / v_ij²`
- **MSD with periodic boundaries**: Minimum image convention for displacements
- **Packing fraction**: `η = (N × πσ³/6) / V`

### Potential Optimizations
- Cell lists for O(N) collision prediction updates
- Numba `@njit` with `cache=True` for all physics
- Preallocated arrays, avoid Python objects in hot loops

---

*Plan generated for Wolfram Winter School 2026 exploration*
