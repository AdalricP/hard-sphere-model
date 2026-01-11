"""
Matplotlib 3D visualization with working sliders, buttons, and particle tracking.
Click on a particle to track it with a trail!
"""

import sys
sys.path.insert(0, '.')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
from mpl_toolkits.mplot3d import Axes3D
from core.events import EventDrivenSimulation, BoundaryCondition


class MatplotlibVisualizer:
    """3D visualization with working UI controls and particle tracking."""

    def __init__(self):
        # Simulation parameters
        self.n = 200
        self.density = 0.3
        self.temperature = 1.0
        self.boundary_type = BoundaryCondition.PERIODIC
        self.events_per_frame = 10

        # State
        self.running = False
        self.sim = None
        self.scat = None
        self.ani = None

        # Tracking state
        self.tracked_particle = None
        self.trail_x = []
        self.trail_y = []
        self.trail_z = []
        self.trail_line = None
        self.tracked_scat = None

        # Setup figure
        self.fig = plt.figure(figsize=(13, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')

        # Adjust layout for controls
        plt.subplots_adjust(left=0.04, right=0.72, bottom=0.08, top=0.95)

        # Initialize simulation
        self._init_simulation()

        # Setup controls
        self._setup_controls()

        # Info text
        self.info_text = self.fig.text(0.74, 0.65, '', fontsize=10,
                                       verticalalignment='top', fontfamily='monospace')

        self._update_info()

        # Setup animation (but don't start it yet)
        self.ani = FuncAnimation(self.fig, self._animate_frame, interval=50, blit=False,
                                 cache_frame_data=False)

        # Enable picking for particle tracking
        self.scat.set_picker(5)  # 5 pixel tolerance
        self.fig.canvas.mpl_connect('pick_event', self._on_pick)

    def _on_pick(self, event):
        """Handle particle click - track that particle."""
        if event.artist != self.scat:
            return

        ind = event.ind[0]  # Index of clicked particle
        self.tracked_particle = ind

        # Reset trail
        self.trail_x = []
        self.trail_y = []
        self.trail_z = []
        if self.trail_line:
            self.trail_line.remove()
            self.trail_line = None
        if self.tracked_scat:
            self.tracked_scat.remove()
            self.tracked_scat = None

        self._update_info()
        print(f"Now tracking particle {ind} - click 'Clear Track' to stop")

    def _init_simulation(self):
        self.sim = EventDrivenSimulation(
            n_particles=self.n,
            density=self.density,
            temperature=self.temperature,
            boundary=self.boundary_type,
            seed=42
        )
        self.sim.initialize_random_gas()
        self._setup_plot()

    def _setup_plot(self):
        self.ax.clear()

        # Set limits
        box_size = self.sim.box_size
        self.ax.set_xlim(0, box_size)
        self.ax.set_ylim(0, box_size)
        self.ax.set_zlim(0, box_size)

        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')

        # Draw box edges
        b = 0, box_size
        edge_color = 'cyan' if self.boundary_type == BoundaryCondition.PERIODIC else 'gray'
        for p1, p2 in [
            ((b[0],b[0],b[0]), (b[1],b[0],b[0])), ((b[1],b[0],b[0]), (b[1],b[1],b[0])),
            ((b[1],b[1],b[0]), (b[0],b[1],b[0])), ((b[0],b[1],b[0]), (b[0],b[0],b[0])),
            ((b[0],b[0],b[1]), (b[1],b[0],b[1])), ((b[1],b[0],b[1]), (b[1],b[1],b[1])),
            ((b[1],b[1],b[1]), (b[0],b[1],b[1])), ((b[0],b[1],b[1]), (b[0],b[0],b[1])),
            ((b[0],b[0],b[0]), (b[0],b[0],b[1])), ((b[1],b[0],b[0]), (b[1],b[0],b[1])),
            ((b[1],b[1],b[0]), (b[1],b[1],b[1])), ((b[0],b[1],b[0]), (b[0],b[1],b[1])),
        ]:
            self.ax.plot3D([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], '-', color=edge_color, alpha=0.3)

        # Create scatter plot
        positions = self.sim.positions
        speeds = np.sqrt(np.sum(self.sim.velocities**2, axis=1))

        # Color by speed: blue (slow) → red (fast)
        # Normalize by expected max speed (~3 * sqrt(T) for Maxwell-Boltzmann)
        max_expected_speed = 3.0 * np.sqrt(self.temperature)
        normalized_speeds = np.clip(speeds / max_expected_speed, 0, 1)
        colors = plt.cm.coolwarm(normalized_speeds)

        self.scat = self.ax.scatter(
            positions[:, 0], positions[:, 1], positions[:, 2],
            c=colors, s=25, alpha=0.8, edgecolors='black', linewidth=0.3, picker=True
        )

        # Reset tracking
        self.trail_x = []
        self.trail_y = []
        self.trail_z = []
        self.trail_line = None
        self.tracked_scat = None

        boundary_name = "Periodic" if self.boundary_type == BoundaryCondition.PERIODIC else "Hard Wall"
        track_info = f" | Tracking: #{self.tracked_particle}" if self.tracked_particle is not None else ""
        self.ax.set_title(f'Hard Sphere MD ({boundary_name}){track_info} - ' + ('RUNNING' if self.running else 'PAUSED'))

    def _setup_controls(self):
        ax_color = 'lightgoldenrodyellow'

        # Play/Pause button
        ax_play = plt.axes([0.74, 0.52, 0.22, 0.05])
        self.btn_play = Button(ax_play, 'Play', color=ax_color, hovercolor='0.975')
        self.btn_play.on_clicked(self._toggle_play)

        # Step button
        ax_step = plt.axes([0.74, 0.45, 0.22, 0.05])
        self.btn_step = Button(ax_step, 'Step', color=ax_color, hovercolor='0.975')
        self.btn_step.on_clicked(self._step)

        # Reset button
        ax_reset = plt.axes([0.74, 0.38, 0.22, 0.05])
        self.btn_reset = Button(ax_reset, 'Reset', color=ax_color, hovercolor='0.975')
        self.btn_reset.on_clicked(self._reset)

        # Boundary toggle
        ax_boundary = plt.axes([0.74, 0.31, 0.22, 0.05])
        self.btn_boundary = Button(ax_boundary, 'Boundary: Periodic', color=ax_color, hovercolor='0.975')
        self.btn_boundary.on_clicked(self._toggle_boundary)

        # Clear tracking button
        ax_clear = plt.axes([0.74, 0.24, 0.22, 0.05])
        self.btn_clear = Button(ax_clear, 'Clear Track', color=ax_color, hovercolor='0.975')
        self.btn_clear.on_clicked(self._clear_track)

        # Speed slider
        ax_speed = plt.axes([0.74, 0.17, 0.22, 0.03])
        self.slider_speed = Slider(ax_speed, 'Speed', 1, 50, valinit=10, valstep=1)

        # Density slider
        ax_density = plt.axes([0.74, 0.12, 0.22, 0.03])
        self.slider_density = Slider(ax_density, 'Density', 0.1, 0.5, valinit=self.density)
        self.slider_density.on_changed(self._on_density_change)

        # Temperature slider
        ax_temp = plt.axes([0.74, 0.07, 0.22, 0.03])
        self.slider_temp = Slider(ax_temp, 'Temp', 0.1, 3.0, valinit=self.temperature)
        self.slider_temp.on_changed(self._on_temp_change)

        # Particles slider
        ax_n = plt.axes([0.74, 0.02, 0.22, 0.03])
        self.slider_n = Slider(ax_n, 'Particles', 50, 500, valinit=self.n, valstep=50)
        self.slider_n.on_changed(self._on_n_change)

    def _clear_track(self, event):
        """Stop tracking the current particle."""
        self.tracked_particle = None
        self.trail_x = []
        self.trail_y = []
        self.trail_z = []
        if self.trail_line:
            self.trail_line.remove()
            self.trail_line = None
        if self.tracked_scat:
            self.tracked_scat.remove()
            self.tracked_scat = None
        self._update_title()
        self._update_info()

    def _toggle_play(self, event):
        self.running = not self.running
        self.btn_play.label.set_text('Pause' if self.running else 'Play')
        self._update_title()

    def _step(self, event):
        self.sim.run_events(int(self.slider_speed.val))
        self._update_plot()

    def _reset(self, event):
        was_running = self.running
        self.running = False
        self.btn_play.label.set_text('Play')
        self.tracked_particle = None
        self.trail_x = []
        self.trail_y = []
        self.trail_z = []
        self.trail_line = None
        self.tracked_scat = None
        self._init_simulation()
        self._update_info()
        self._update_title()
        if was_running:
            self.running = True
            self.btn_play.label.set_text('Pause')
            self._update_title()
        plt.draw()

    def _toggle_boundary(self, event):
        if self.boundary_type == BoundaryCondition.PERIODIC:
            self.boundary_type = BoundaryCondition.HARD_WALL
            self.btn_boundary.label.set_text('Boundary: Hard Wall')
        else:
            self.boundary_type = BoundaryCondition.PERIODIC
            self.btn_boundary.label.set_text('Boundary: Periodic')
        self._reset(None)

    def _on_density_change(self, val):
        self.density = val
        self._reset(None)

    def _on_temp_change(self, val):
        self.temperature = val
        self._reset(None)

    def _on_n_change(self, val):
        self.n = int(val)
        self._reset(None)

    def _update_title(self):
        boundary_name = "Periodic" if self.boundary_type == BoundaryCondition.PERIODIC else "Hard Wall"
        track_info = f" | Tracking: #{self.tracked_particle}" if self.tracked_particle is not None else ""
        self.ax.set_title(f'Hard Sphere MD ({boundary_name}){track_info} - ' + ('RUNNING' if self.running else 'PAUSED'))

    def _update_plot(self):
        if self.scat is None:
            return

        positions = self.sim.positions
        speeds = np.sqrt(np.sum(self.sim.velocities**2, axis=1))

        # Update all particle positions and colors
        self.scat._offsets3d = (positions[:, 0], positions[:, 1], positions[:, 2])

        # Color by speed: blue (slow) → red (fast)
        max_expected_speed = 3.0 * np.sqrt(self.temperature)
        normalized_speeds = np.clip(speeds / max_expected_speed, 0, 1)
        colors = plt.cm.coolwarm(normalized_speeds)
        self.scat.set_color(colors)

        # Update tracked particle
        if self.tracked_particle is not None and self.tracked_particle < len(positions):
            # Update trail
            self.trail_x.append(positions[self.tracked_particle, 0])
            self.trail_y.append(positions[self.tracked_particle, 1])
            self.trail_z.append(positions[self.tracked_particle, 2])

            # Limit trail length
            max_trail = 200
            if len(self.trail_x) > max_trail:
                self.trail_x = self.trail_x[-max_trail:]
                self.trail_y = self.trail_y[-max_trail:]
                self.trail_z = self.trail_z[-max_trail:]

            # Draw trail
            if self.trail_line:
                self.trail_line.remove()
            self.trail_line = self.ax.plot3D(self.trail_x, self.trail_y, self.trail_z, 'r-', linewidth=2, alpha=0.7)[0]

            # Highlight tracked particle with a larger marker
            if self.tracked_scat:
                self.tracked_scat.remove()
            self.tracked_scat = self.ax.scatter(
                [positions[self.tracked_particle, 0]],
                [positions[self.tracked_particle, 1]],
                [positions[self.tracked_particle, 2]],
                c='yellow', s=200, edgecolors='red', linewidth=2, alpha=0.9, zorder=10
            )

        self._update_info()

    def _update_info(self):
        if self.sim is None:
            return

        t = self.sim.calendar.current_time
        temp = self.sim.get_temperature()
        ke = self.sim.get_state()['energy']
        box_size = self.sim.box_size

        info = f"Particles: {self.n}\n"
        info += f"Density: {self.density:.2f}\n"
        info += f"Temperature: {temp:.2f}\n"
        info += f"Time: {t:.1f}\n"
        info += f"Energy: {ke:.1f}\n"
        info += f"Box: {box_size:.2f}³\n"
        info += f"Speed: {int(self.slider_speed.val)}\n"

        if self.tracked_particle is not None:
            pos = self.sim.positions[self.tracked_particle]
            vel = self.sim.velocities[self.tracked_particle]
            speed = np.linalg.norm(vel)
            info += f"\n Tracking #{self.tracked_particle}\n"
            info += f" Pos: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})\n"
            info += f" Speed: {speed:.2f}"

        self.info_text.set_text(info)

    def _animate_frame(self, frame):
        """Called by FuncAnimation on each frame."""
        if self.running:
            self.sim.run_events(int(self.slider_speed.val))
            self._update_plot()
            self._update_title()
        return self.scat,


def main():
    viz = MatplotlibVisualizer()
    plt.show()


if __name__ == "__main__":
    print("=" * 60)
    print("  3D Hard Sphere Molecular Dynamics Visualizer")
    print("=" * 60)
    print("\nClick on any particle to TRACK it with a trail!")
    print("Controls:")
    print("  [Play]  - Start/Stop simulation")
    print("  [Step]  - Advance one frame")
    print("  [Reset] - Restart simulation")
    print("  [Boundary] - Toggle Periodic/Hard Wall")
    print("  [Clear Track] - Stop tracking particle")
    print("  [Sliders] - Adjust Speed, Density, Temp")
    print("\nMouse: Drag to rotate view")
    print("=" * 60)

    main()
