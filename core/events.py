"""
Event scheduling and priority queue management for event-driven MD.
Maintains a calendar of upcoming collisions and efficiently updates
after each collision event.
"""

import heapq
import numpy as np
from typing import List, Tuple, Optional, Dict, Set
from dataclasses import dataclass, field
from enum import Enum

from core.physics import (
    compute_pair_collision_time,
    compute_pair_collision_time_periodic,
    compute_wall_collision_time,
    resolve_elastic_collision,
    resolve_wall_collision,
    wrap_positions_inplace,
    compute_kinetic_energy,
)


class BoundaryCondition(Enum):
    """Boundary condition types."""
    PERIODIC = "periodic"
    HARD_WALL = "hard_wall"


class EventType(Enum):
    """Types of collision events."""
    PAIR_COLLISION = "pair"
    WALL_COLLISION = "wall"


@dataclass(order=True)
class CollisionEvent:
    """
    A collision event in the priority queue.

    Events are ordered by collision time (smallest first).
    """
    time: float
    event_type: EventType = field(compare=False)
    particles: Tuple[int, ...] = field(compare=False)
    wall_axis: int = field(default=-1, compare=False)

    def __repr__(self):
        if self.event_type == EventType.PAIR_COLLISION:
            return f"PairCollision(t={self.time:.4f}, p={self.particles})"
        else:
            return f"WallCollision(t={self.time:.4f}, p={self.particles[0]}, wall={self.wall_axis})"


@dataclass
class CollisionPair:
    """Track collision times for a specific particle pair."""
    time: float
    valid: bool = True


@dataclass
class WallCollision:
    """Track collision times for a specific particle with walls."""
    time: float
    wall_axis: int  # 0, 1, 2 for x, y, z
    valid: bool = True


class EventCalendar:
    """
    Manages the event calendar for event-driven molecular dynamics.

    The calendar maintains:
    1. A priority queue of all upcoming events (heapq)
    2. Lookup structures for efficient updates

    After each collision:
    - Only affected collision events are invalidated
    - New collision times are computed for affected particles
    """

    INF = float('inf')

    def __init__(
        self,
        n_particles: int,
        box_size: float,
        diameter: float = 1.0,
        boundary: BoundaryCondition = BoundaryCondition.PERIODIC
    ):
        """
        Initialize the event calendar.

        Args:
            n_particles: Number of particles
            box_size: Cubic box side length
            diameter: Sphere diameter
            boundary: Boundary condition type
        """
        self.n = n_particles
        self.box_size = box_size
        self.diameter = diameter
        self.radius = diameter / 2.0
        self.boundary = boundary

        # Priority queue of events (heapq)
        self.queue: List[CollisionEvent] = []

        # Track current positions and velocities
        self.positions = np.zeros((n_particles, 3))
        self.velocities = np.zeros((n_particles, 3))

        # Pair collision lookup: (i, j) -> CollisionPair
        self.pair_collisions: Dict[Tuple[int, int], CollisionPair] = {}

        # Wall collision lookup: i -> WallCollision
        self.wall_collisions: List[Optional[WallCollision]] = [None] * n_particles

        # Current simulation time
        self.current_time = 0.0

        # Statistics
        self.total_events_processed = 0
        self.pair_collisions_processed = 0
        self.wall_collisions_processed = 0

    def set_state(self, positions: np.ndarray, velocities: np.ndarray):
        """
        Set the current state of the system.

        Args:
            positions: Array of shape (N, 3)
            velocities: Array of shape (N, 3)
        """
        self.positions = positions.copy()
        self.velocities = velocities.copy()

    def initialize_calendar(self):
        """
        Compute all initial collision times and populate the calendar.

        This is O(N^2) for pair collisions and O(N) for wall collisions.
        """
        self.queue.clear()
        self.pair_collisions.clear()
        self.wall_collisions = [None] * self.n

        # Compute all pair collision times
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if self.boundary == BoundaryCondition.PERIODIC:
                    t, collides = compute_pair_collision_time_periodic(
                        self.positions[i],
                        self.positions[j],
                        self.velocities[i],
                        self.velocities[j],
                        self.box_size,
                        self.diameter
                    )
                else:
                    t, collides = compute_pair_collision_time(
                        self.positions[i],
                        self.positions[j],
                        self.velocities[i],
                        self.velocities[j],
                        self.diameter
                    )

                if collides and t < self.INF:
                    pair = (i, j)
                    self.pair_collisions[pair] = CollisionPair(t, valid=True)
                    heapq.heappush(self.queue, CollisionEvent(
                        self.current_time + t,
                        EventType.PAIR_COLLISION,
                        pair
                    ))

        # Compute all wall collision times (for hard wall mode)
        if self.boundary == BoundaryCondition.HARD_WALL:
            for i in range(self.n):
                t, wall_axis = compute_wall_collision_time(
                    self.positions[i],
                    self.velocities[i],
                    self.box_size,
                    self.radius
                )

                if t < self.INF and wall_axis >= 0:
                    self.wall_collisions[i] = WallCollision(t, wall_axis, valid=True)
                    heapq.heappush(self.queue, CollisionEvent(
                        self.current_time + t,
                        EventType.WALL_COLLISION,
                        (i,),
                        wall_axis
                    ))

    def get_next_event(self) -> Optional[CollisionEvent]:
        """
        Get the next valid event from the calendar.

        Skips invalid events (caused by previous collisions).

        For wall collisions, we check if the event is in the future and
        hasn't been invalidated. The stored wc.time is not used for validation
        since it's relative to initialization time, not current time.

        Returns:
            Next valid CollisionEvent, or None if no events remaining
        """
        while self.queue:
            event = heapq.heappop(self.queue)

            # Check if event is still valid
            if event.event_type == EventType.PAIR_COLLISION:
                pair = event.particles
                if pair in self.pair_collisions:
                    cp = self.pair_collisions[pair]
                    if cp.valid and abs(event.time - (self.current_time + cp.time)) < 1e-10:
                        return event

            elif event.event_type == EventType.WALL_COLLISION:
                i = event.particles[0]
                wc = self.wall_collisions[i]
                # For wall collisions, check: valid, not in the past, and matches expected wall
                if wc is not None and wc.valid:
                    # Check if event is in the future (or very recent, accounting for FP errors)
                    if event.time >= self.current_time - 1e-10:
                        # Also verify the wall axis matches (sanity check)
                        if event.wall_axis == wc.wall_axis:
                            return event

        return None

    def invalidate_particle_collisions(self, particle: int):
        """
        Invalidate all collisions involving the given particle.

        Args:
            particle: Particle index
        """
        # Invalidate pair collisions
        for i in range(self.n):
            if i == particle:
                continue

            pair = (min(i, particle), max(i, particle))
            if pair in self.pair_collisions:
                self.pair_collisions[pair].valid = False

        # Invalidate wall collision
        if self.wall_collisions[particle] is not None:
            self.wall_collisions[particle].valid = False

    def update_particle_collisions(self, particle: int):
        """
        Recompute and schedule all collisions for the given particle.

        Args:
            particle: Particle index
        """
        # Update pair collisions
        for i in range(self.n):
            if i == particle:
                continue

            pair = (min(i, particle), max(i, particle))

            if self.boundary == BoundaryCondition.PERIODIC:
                t, collides = compute_pair_collision_time_periodic(
                    self.positions[particle],
                    self.positions[i],
                    self.velocities[particle],
                    self.velocities[i],
                    self.box_size,
                    self.diameter
                )
            else:
                t, collides = compute_pair_collision_time(
                    self.positions[particle],
                    self.positions[i],
                    self.velocities[particle],
                    self.velocities[i],
                    self.diameter
                )

            if collides and t < self.INF:
                self.pair_collisions[pair] = CollisionPair(t, valid=True)
                heapq.heappush(self.queue, CollisionEvent(
                    self.current_time + t,
                    EventType.PAIR_COLLISION,
                    pair
                ))

        # Update wall collisions
        if self.boundary == BoundaryCondition.HARD_WALL:
            t, wall_axis = compute_wall_collision_time(
                self.positions[particle],
                self.velocities[particle],
                self.box_size,
                self.radius
            )

            if t < self.INF and wall_axis >= 0:
                self.wall_collisions[particle] = WallCollision(t, wall_axis, valid=True)
                heapq.heappush(self.queue, CollisionEvent(
                    self.current_time + t,
                    EventType.WALL_COLLISION,
                    (particle,),
                    wall_axis
                ))

    def advance_to_event(self, event: CollisionEvent):
        """
        Advance all particles to the collision time.

        Args:
            event: The collision event to advance to
        """
        dt = event.time - self.current_time
        self.current_time = event.time

        # Update positions: r(t) = r(0) + v*dt
        for i in range(self.n):
            self.positions[i] += self.velocities[i] * dt

        # Apply periodic boundary conditions if needed
        if self.boundary == BoundaryCondition.PERIODIC:
            wrap_positions_inplace(self.positions, self.box_size)

    def process_pair_collision(self, event: CollisionEvent):
        """
        Process a pair collision event.

        Args:
            event: Pair collision event with particles (i, j)
        """
        i, j = event.particles

        # Resolve collision (update velocities)
        v1_new, v2_new = resolve_elastic_collision(
            self.velocities[i],
            self.velocities[j],
            self.positions[i],
            self.positions[j]
        )

        self.velocities[i] = v1_new
        self.velocities[j] = v2_new

        # Invalidate old collisions for i and j
        self.invalidate_particle_collisions(i)
        self.invalidate_particle_collisions(j)

        # Schedule new collisions for i and j
        self.update_particle_collisions(i)
        self.update_particle_collisions(j)

        # Update statistics
        self.total_events_processed += 1
        self.pair_collisions_processed += 1

    def process_wall_collision(self, event: CollisionEvent):
        """
        Process a wall collision event.

        Args:
            event: Wall collision event
        """
        i = event.particles[0]
        wall_axis = event.wall_axis

        # Resolve wall collision (specular reflection)
        self.velocities[i] = resolve_wall_collision(self.velocities[i], wall_axis)

        # Invalidate old collisions for i
        self.invalidate_particle_collisions(i)

        # Schedule new collisions for i
        self.update_particle_collisions(i)

        # Update statistics
        self.total_events_processed += 1
        self.wall_collisions_processed += 1

    def get_kinetic_energy(self) -> float:
        """Get current total kinetic energy."""
        return compute_kinetic_energy(self.velocities)

    def get_temperature(self) -> float:
        """Get current temperature."""
        ke = self.get_kinetic_energy()
        return ke / (1.5 * self.n)

    def get_statistics(self) -> dict:
        """Get simulation statistics."""
        return {
            'current_time': self.current_time,
            'total_events': self.total_events_processed,
            'pair_collisions': self.pair_collisions_processed,
            'wall_collisions': self.wall_collisions_processed,
            'temperature': self.get_temperature(),
            'kinetic_energy': self.get_kinetic_energy(),
        }


class EventDrivenSimulation:
    """
    High-level interface for event-driven hard sphere MD.

    This class provides a clean API for running the simulation,
    tracking observables, and accessing state.
    """

    def __init__(
        self,
        n_particles: int = 500,
        density: float = 0.3,
        diameter: float = 1.0,
        temperature: float = 1.0,
        boundary: BoundaryCondition = BoundaryCondition.PERIODIC,
        seed: Optional[int] = None
    ):
        """
        Initialize the simulation.

        Args:
            n_particles: Number of particles
            density: Number density (N/V), determines box size
            diameter: Sphere diameter
            temperature: Initial temperature (for velocity scaling)
            boundary: Boundary condition type
            seed: Random seed for reproducibility
        """
        self.n = n_particles
        self.density = density
        self.diameter = diameter
        self.temperature = temperature
        self.boundary = boundary

        # Calculate box size from density: V = N / rho, L = V^(1/3)
        self.box_size = (n_particles / density) ** (1/3)

        # Set random seed if provided
        if seed is not None:
            np.random.seed(seed)

        # Initialize state (will be properly initialized later)
        self.positions = np.zeros((n_particles, 3))
        self.velocities = np.zeros((n_particles, 3))
        self.initial_positions = np.zeros((n_particles, 3))

        # Event calendar
        self.calendar = EventCalendar(
            n_particles, self.box_size, diameter, boundary
        )

        # Observables history
        self.time_history = []
        self.energy_history = []
        self.msd_history = []
        self.temperature_history = []

        # MSD tracking
        self.msd_particles = np.zeros((n_particles, 3), dtype=np.float64)
        self.msd_unwrapped_positions = np.zeros((n_particles, 3), dtype=np.float64)

    def initialize_random_gas(self):
        """
        Initialize particles at random positions with random velocities.
        Rejects overlapping configurations.
        """
        radius = self.diameter / 2.0

        # Place particles randomly, avoiding overlaps
        for i in range(self.n):
            placed = False
            attempts = 0
            max_attempts = 10000

            while not placed and attempts < max_attempts:
                pos = np.random.uniform(
                    radius,
                    self.box_size - radius,
                    3
                )

                # Check for overlaps with existing particles
                overlap = False
                for j in range(i):
                    dr = pos - self.positions[j]

                    # Minimum image for periodic
                    if self.boundary == BoundaryCondition.PERIODIC:
                        dr = self._minimum_image(dr)

                    if np.linalg.norm(dr) < self.diameter:
                        overlap = True
                        break

                if not overlap:
                    self.positions[i] = pos
                    placed = True

                attempts += 1

            if not placed:
                raise RuntimeError(f"Could not place particle {i} without overlap")

        # Initialize velocities from Maxwell-Boltzmann distribution
        self.velocities = np.random.normal(0, np.sqrt(self.temperature), (self.n, 3))

        # Remove center of mass motion
        v_cm = np.mean(self.velocities, axis=0)
        self.velocities -= v_cm

        # Rescale to exact temperature
        current_T = self._compute_temperature()
        if current_T > 0:
            scale = np.sqrt(self.temperature / current_T)
            self.velocities *= scale

        # Store initial state
        self.initial_positions = self.positions.copy()
        self.msd_unwrapped_positions = self.positions.copy()

        # Set up event calendar
        self.calendar.set_state(self.positions, self.velocities)
        self.calendar.initialize_calendar()

    def initialize_fcc_lattice(self):
        """
        Initialize particles in an FCC crystal lattice.
        Good for studying melting and solid-liquid transitions.
        """
        # For FCC, we need 4 atoms per unit cell
        # Calculate unit cell size from number density
        n_cells = int(np.ceil(self.n / 4) ** (1/3))
        a = self.box_size / n_cells  # Lattice constant

        # FCC basis positions (in units of lattice constant)
        basis = np.array([
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ])

        # Place particles
        count = 0
        for ix in range(n_cells):
            for iy in range(n_cells):
                for iz in range(n_cells):
                    for b in basis:
                        if count >= self.n:
                            break

                        pos = (np.array([ix, iy, iz]) + b) * a

                        # Center in box
                        offset = (self.box_size - n_cells * a) / 2
                        pos += offset

                        self.positions[count] = pos
                        count += 1

                    if count >= self.n:
                        break
                if count >= self.n:
                    break
            if count >= self.n:
                break

        # Initialize velocities (small random perturbations for crystal)
        # This allows the system to equilibrate while starting ordered
        self.velocities = np.random.normal(0, np.sqrt(self.temperature) * 0.1, (self.n, 3))

        # Remove center of mass motion
        v_cm = np.mean(self.velocities, axis=0)
        self.velocities -= v_cm

        # Rescale to exact temperature
        current_T = self._compute_temperature()
        if current_T > 0:
            scale = np.sqrt(self.temperature / current_T)
            self.velocities *= scale

        # Store initial state
        self.initial_positions = self.positions.copy()
        self.msd_unwrapped_positions = self.positions.copy()

        # Set up event calendar
        self.calendar.set_state(self.positions, self.velocities)
        self.calendar.initialize_calendar()

    def _minimum_image(self, dr: np.ndarray) -> np.ndarray:
        """Apply minimum image convention to displacement vector."""
        if self.boundary == BoundaryCondition.PERIODIC:
            half_box = self.box_size / 2.0
            for i in range(3):
                while dr[i] > half_box:
                    dr[i] -= self.box_size
                while dr[i] < -half_box:
                    dr[i] += self.box_size
        return dr

    def _compute_temperature(self) -> float:
        """Compute current temperature."""
        v_sq = np.sum(self.velocities ** 2)
        return v_sq / (3.0 * self.n)

    def step(self) -> bool:
        """
        Execute one event (collision).

        Returns:
            True if an event was processed, False if no events remain
        """
        event = self.calendar.get_next_event()

        if event is None:
            return False

        # Advance to collision time
        self.calendar.advance_to_event(event)

        # Update unwrapped positions for MSD (accounting for periodic wraps)
        if self.boundary == BoundaryCondition.PERIODIC:
            # Check for periodic crossings
            for i in range(self.n):
                for j in range(3):
                    # Detect crossing
                    if self.positions[i, j] < self.diameter/2:
                        if self.msd_unwrapped_positions[i, j] - self.positions[i, j] > self.box_size / 2:
                            self.msd_unwrapped_positions[i, j] -= self.box_size
                    elif self.positions[i, j] > self.box_size - self.diameter/2:
                        if self.positions[i, j] - self.msd_unwrapped_positions[i, j] > self.box_size / 2:
                            self.msd_unwrapped_positions[i, j] += self.box_size

                # Update unwrapped position
                self.msd_unwrapped_positions[i] = self.positions[i].copy()

        # Process the collision
        if event.event_type == EventType.PAIR_COLLISION:
            self.calendar.process_pair_collision(event)
        else:
            self.calendar.process_wall_collision(event)

        # Update state
        self.positions = self.calendar.positions.copy()
        self.velocities = self.calendar.velocities.copy()

        # Record observables periodically
        self._record_observables()

        return True

    def run_events(self, n_events: int):
        """
        Run a specified number of collision events.

        Args:
            n_events: Number of events to process
        """
        for _ in range(n_events):
            if not self.step():
                break

    def run_to_time(self, target_time: float):
        """
        Run simulation until a specific time is reached.

        Args:
            target_time: Target simulation time
        """
        while self.calendar.current_time < target_time:
            if not self.step():
                break

    def _record_observables(self):
        """Record current observables for analysis."""
        self.time_history.append(self.calendar.current_time)
        self.energy_history.append(self.calendar.get_kinetic_energy())
        self.temperature_history.append(self.calendar.get_temperature())

        # Compute MSD
        if self.boundary == BoundaryCondition.PERIODIC:
            # Use unwrapped positions
            dr = self.msd_unwrapped_positions - self.initial_positions
        else:
            dr = self.positions - self.initial_positions

        msd = np.mean(np.sum(dr ** 2, axis=1))
        self.msd_history.append(msd)

    def get_temperature(self) -> float:
        """Get current temperature."""
        return self._compute_temperature()

    def get_state(self) -> dict:
        """Get current simulation state."""
        return {
            'positions': self.positions.copy(),
            'velocities': self.velocities.copy(),
            'time': self.calendar.current_time,
            'energy': self.calendar.get_kinetic_energy(),
            'temperature': self.calendar.get_temperature(),
            'statistics': self.calendar.get_statistics(),
        }

    def get_observables(self) -> dict:
        """Get observable history."""
        return {
            'time': np.array(self.time_history),
            'energy': np.array(self.energy_history),
            'temperature': np.array(self.temperature_history),
            'msd': np.array(self.msd_history),
        }


if __name__ == "__main__":
    # Quick test of the event system
    print("Testing event-driven simulation...")

    # Create a small simulation
    sim = EventDrivenSimulation(
        n_particles=50,
        density=0.1,
        temperature=1.0,
        boundary=BoundaryCondition.PERIODIC,
        seed=42
    )

    sim.initialize_random_gas()

    print(f"Initialized {sim.n} particles")
    print(f"Box size: {sim.box_size:.3f}")
    print(f"Initial T: {sim.get_temperature():.3f}")
    print(f"Initial E: {sim.get_state()['energy']:.3f}")

    # Run a few events
    print("\nRunning 100 events...")
    sim.run_events(100)

    print(f"After 100 events:")
    print(f"  Time: {sim.calendar.current_time:.3f}")
    print(f"  T: {sim.get_temperature():.3f}")
    print(f"  E: {sim.get_state()['energy']:.3f}")
    print(f"  Energy drift: {abs(sim.energy_history[-1] - sim.energy_history[0]) / sim.energy_history[0]:.2e}")

    print("\nEvent system test complete!")
