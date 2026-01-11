#!/usr/bin/env python
"""
Matplotlib 3D Visualizer - WORKING BUTTONS!
Run with: python visualize.py
"""

import sys
sys.path.insert(0, '.')

if __name__ == "__main__":
    print("=" * 60)
    print("  3D Hard Sphere Molecular Dynamics Visualizer")
    print("=" * 60)
    print("\nStarting Matplotlib visualization...")
    print("Use the buttons and sliders on the RIGHT panel:\n")
    print("  [Play]  - Start/Stop simulation")
    print("  [Step]  - Advance one frame")
    print("  [Reset] - Restart simulation")
    print("  [Boundary] - Toggle Periodic/Hard Wall")
    print("  [Sliders] - Adjust Speed, Density, Temp, Particles")
    print("\nMouse: Drag to rotate view")
    print("=" * 60)

    import matplotlib.pyplot as plt
    from viz.matplotlib_viz import MatplotlibVisualizer

    viz = MatplotlibVisualizer()
    plt.show()
