"""
VPython 3D visualization with KEYBOARD CONTROLS.
Buttons are unreliable, so use keys instead!
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from vpython import *
from core.events import EventDrivenSimulation, BoundaryCondition

# Print controls
print("=" * 60)
print("  KEYBOARD CONTROLS")
print("=" * 60)
print("  [SPACE] - Play/Pause")
print("  [S]     - Step (advance one frame)")
print("  [R]     - Reset")
print("  [B]     - Toggle Boundary (Periodic/Hard Wall)")
print("  [T]     - Toggle Trails")
print("  [1-5]   - Set Speed (1=slow, 5=fast)")
print("  [Q]     - Quit")
print("=" * 60)


class HardSphereVisualizer:
    """Interactive 3D visualization with keyboard controls."""

    def __init__(self, n_particles=300, density=0.3, temperature=1.0):
        self.n = n_particles
        self.density = density
        self.temperature = temperature
        self.boundary_type = BoundaryCondition.PERIODIC
        self.show_trails = False
        self.events_per_frame = 10
        self.running = False

        # Scene setup
        scene.width = 1000
        scene.height = 700
        scene.title = '<b>3D Hard Sphere MD</b> | Controls: SPACE=play, S=step, R=reset, B=boundary, T=trails, 1-5=speed'
        scene.background = color.black
        scene.center = vector(0, 0, 0)
        scene.forward = vector(-0.5, -0.3, -1)
        scene.range = 8
        scene.userzoom = True
        scene.userspin = True
        scene.userpan = True

        # Initialize
        self.spheres = []
        self.box_edges = []
        self._init_simulation()

        # Info display
        self.info_label = label(
            pos=vector(0, self.sim.box_size * 0.7, 0),
            text='',
            height=14,
            color=color.yellow,
            opacity=0,
            box=False,
            align='center'
        )

        # Setup keyboard bindings
        scene.bind('keydown', self._on_key)

        self._update_info()

        # Start with instructions
        self.instructions_label = label(
            pos=vector(0, -self.sim.box_size * 0.7, 0),
            text='SPACE=Play  S=Step  R=Reset  B=Boundary  T=Trails  1-5=Speed',
            height=12,
            color=color.white,
            opacity=0,
            box=False,
            align='center'
        )

    def _init_simulation(self):
        self.sim = EventDrivenSimulation(
            n_particles=self.n,
            density=self.density,
            temperature=self.temperature,
            boundary=self.boundary_type,
            seed=42
        )
        self.sim.initialize_random_gas()

        # Clear old objects
        for s in self.spheres:
            s.visible = False
            del s
        for e in self.box_edges:
            e.visible = False
            del e

        self.spheres = []
        self.box_edges = []
        self._create_scene_objects()

    def _create_scene_objects(self):
        box_size = self.sim.box_size
        radius = (self.sim.diameter / 2.0) * 0.5

        # Create spheres
        for i in range(self.n):
            pos = self.sim.positions[i]
            center_pos = vector(pos[0] - box_size/2, pos[1] - box_size/2, pos[2] - box_size/2)
            self.spheres.append(sphere(pos=center_pos, radius=radius, color=vector(0.3, 0.7, 1.0)))

        # Draw box edges
        b = box_size / 2
        r = box_size * 0.003
        c = color.cyan if self.boundary_type == BoundaryCondition.PERIODIC else color.gray

        for p1, p2 in [
            ((-b,-b,-b), (b,-b,-b)), ((b,-b,-b), (b,b,-b)), ((b,b,-b), (-b,b,-b)), ((-b,b,-b), (-b,-b,-b)),
            ((-b,-b,b), (b,-b,b)), ((b,-b,b), (b,b,b)), ((b,b,b), (-b,b,b)), ((-b,b,b), (-b,-b,b)),
            ((-b,-b,-b), (-b,-b,b)), ((b,-b,-b), (b,-b,b)), ((b,b,-b), (b,b,b)), ((-b,b,-b), (-b,b,b)),
        ]:
            self.box_edges.append(curve(pos=[vector(*p1), vector(*p2)], color=c, radius=r))

    def _on_key(self, evt):
        key = evt.key
        print(f"Key: {key}")  # Debug

        if key == ' ':
            self.running = not self.running
            if self.running:
                self._run_loop()
        elif key == 's':
            self._step()
        elif key == 'r':
            self.running = False
            self._init_simulation()
            self._update_visuals()
            self._update_info()
        elif key == 'b':
            self.boundary_type = (BoundaryCondition.HARD_WALL if
                                  self.boundary_type == BoundaryCondition.PERIODIC
                                  else BoundaryCondition.PERIODIC)
            self._init_simulation()
            self._update_visuals()
            self._update_info()
        elif key == 't':
            self.show_trails = not self.show_trails
            for s in self.spheres:
                s.make_trail = self.show_trails
                s.retain = 20 if self.show_trails else 0
                s.clear_trail()
            self._update_info()
        elif key in '12345':
            speeds = [1, 5, 10, 25, 50]
            self.events_per_frame = speeds[int(key) - 1]
            self._update_info()
        elif key == 'q':
            self.running = False

    def _step(self):
        self.sim.run_events(self.events_per_frame)
        self._update_visuals()
        self._update_info()

    def _update_visuals(self):
        box_size = self.sim.box_size
        speeds = np.sqrt(np.sum(self.sim.velocities**2, axis=1))

        for i, s in enumerate(self.spheres):
            pos = self.sim.positions[i]
            s.pos = vector(pos[0] - box_size/2, pos[1] - box_size/2, pos[2] - box_size/2)
            speed_ratio = min(speeds[i] / (2.0 * np.sqrt(self.temperature)), 1.0)
            s.color = vector(speed_ratio, 0.6, 1.0 - speed_ratio)

    def _update_info(self):
        t = self.sim.calendar.current_time
        temp = self.sim.get_temperature()
        state = "▶ RUNNING" if self.running else "⏸ PAUSED"
        boundary = "Periodic" if self.boundary_type == BoundaryCondition.PERIODIC else "Hard Wall"

        self.info_label.text = f"{state} | {self.n} particles | {boundary} | T={temp:.2f} | t={t:.1f} | Speed={self.events_per_frame}"

    def _run_loop(self):
        if not self.running:
            return
        self._step()
        rate(30)
        self._run_loop()


def main():
    viz = HardSphereVisualizer(n_particles=300, density=0.3, temperature=1.0)
    print("\n✓ Visualization loaded. Click in the browser window and use keyboard controls.")
    print("  Press [SPACE] to start/pause")


if __name__ == "__main__":
    main()
