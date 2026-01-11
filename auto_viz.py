"""
Auto-running visualization - starts playing immediately.
Use this if buttons don't work in browser.
"""

import sys
sys.path.insert(0, '.')

from vpython import *
from core.events import EventDrivenSimulation, BoundaryCondition
import numpy as np

# Setup scene
scene.width = 1000
scene.height = 700
scene.title = '3D Hard Sphere MD (Auto-Play)'
scene.background = color.black
scene.forward = vector(-0.5, -0.3, -1)

# Create simulation
sim = EventDrivenSimulation(
    n_particles=250,
    density=0.3,
    temperature=1.0,
    boundary=BoundaryCondition.PERIODIC,
    seed=42
)
sim.initialize_random_gas()

# Create spheres
box_size = sim.box_size
radius = (sim.diameter / 2.0) * 0.5
spheres = []

print(f"Creating {sim.n} spheres...")
for i in range(sim.n):
    pos = sim.positions[i]
    center_pos = vector(pos[0] - box_size/2, pos[1] - box_size/2, pos[2] - box_size/2)
    spheres.append(sphere(pos=center_pos, radius=radius, color=vector(0.3, 0.7, 1.0)))

# Draw box edges
b = box_size / 2
r = box_size * 0.003
for p1, p2 in [
    ((-b,-b,-b), (b,-b,-b)), ((b,-b,-b), (b,b,-b)), ((b,b,-b), (-b,b,-b)), ((-b,b,-b), (-b,-b,-b)),
    ((-b,-b,b), (b,-b,b)), ((b,-b,b), (b,b,b)), ((b,b,b), (-b,b,b)), ((-b,b,b), (-b,-b,b)),
    ((-b,-b,-b), (-b,-b,b)), ((b,-b,-b), (b,-b,b)), ((b,b,-b), (b,b,b)), ((-b,b,-b), (-b,b,b)),
]:
    curve(pos=[vector(*p1), vector(*p2)], color=color.cyan, radius=r)

# Info label
info_label = label(pos=vector(0, box_size*0.7, 0), text='', height=14, color=color.white, opacity=0, box=False)

print("Starting simulation... (Close browser window to stop)")
print("You can still drag to rotate, scroll to zoom")

running = True

while running:
    sim.run_events(10)

    speeds = np.sqrt(np.sum(sim.velocities**2, axis=1))

    for i, s in enumerate(spheres):
        pos = sim.positions[i]
        s.pos = vector(pos[0] - box_size/2, pos[1] - box_size/2, pos[2] - box_size/2)
        speed_ratio = min(speeds[i] / 2.0, 1.0)
        s.color = vector(speed_ratio, 0.6, 1.0 - speed_ratio)

    t = sim.calendar.current_time
    temp = sim.get_temperature()
    info_label.text = f"{sim.n} particles | ρ = {sim.density:.2f} | T = {temp:.2f} | t = {t:.1f}"

    rate(30)
