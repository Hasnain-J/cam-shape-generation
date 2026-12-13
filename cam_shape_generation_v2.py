import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

MAX_STRAIN = 0.70
ENERGY_FACTOR = 1.4
NUM_BUNGEES = 2
HIP_BEND_DEG = 115
CAM_SWEEP = 2 * np.pi
MIN_ARM = 0.03  # m
MAX_ARM = 1.00  # m
STEPS = 720

# Polynomials use descending powers. Hip angle is in degrees.
hip_torque = np.poly1d([5.3e-7, -0.000101, 0.00058868, 0.587217, 0])
bungee_force = np.poly1d([-481.34, 1151, -950.92, 408.75, 0])

hip_work_primitive = np.polyint(hip_torque)
bungee_work_primitive = np.polyint(bungee_force)


def target_work(hip_angle_deg):
    return (
        ENERGY_FACTOR
        * np.deg2rad(1)
        * (hip_work_primitive(hip_angle_deg) - hip_work_primitive(0))
    )


def bungee_work_per_metre(strain):
    return NUM_BUNGEES * (
        bungee_work_primitive(strain) - bungee_work_primitive(0)
    )


total_work = target_work(HIP_BEND_DEG)
rest_length = total_work / bungee_work_per_metre(MAX_STRAIN)
max_extension = MAX_STRAIN * rest_length

cam_edges = np.linspace(0, CAM_SWEEP, STEPS + 1)
hip_edges = np.linspace(0, HIP_BEND_DEG, STEPS + 1)
target_energy = target_work(hip_edges)

cam_step = cam_edges[1] - cam_edges[0]
hip_step = np.deg2rad(hip_edges[1] - hip_edges[0])

extensions = np.zeros(STEPS + 1)
moment_arms = np.zeros(STEPS)
limited_steps = 0

for i in range(STEPS):
    desired_extension = brentq(
        lambda extension: (
            rest_length * bungee_work_per_metre(extension / rest_length)
            - target_energy[i + 1]
        ),
        0,
        max_extension,
    )

    current_extension = extensions[i]
    lower = current_extension + MIN_ARM * cam_step
    upper = min(current_extension + MAX_ARM * cam_step, max_extension)

    if lower > upper + 1e-12:
        raise RuntimeError(
            f"At {hip_edges[i]:.2f}° hip bend, the minimum moment arm "
            "would exceed the 70% bungee extension limit."
        )

    next_extension = np.clip(desired_extension, min(lower, upper), upper)
    if abs(next_extension - desired_extension) > 1e-9:
        limited_steps += 1

    extensions[i + 1] = next_extension
    moment_arms[i] = (next_extension - current_extension) / cam_step

stored_work = rest_length * bungee_work_per_metre(extensions / rest_length)
predicted_torque = np.diff(stored_work) / hip_step
target_torque = np.diff(target_energy) / hip_step
hip_midpoints = (hip_edges[:-1] + hip_edges[1:]) / 2
cam_midpoints = (cam_edges[:-1] + cam_edges[1:]) / 2

print(f"Target stored energy: {total_work:.2f} J")
print(f"Unstretched length per bungee: {rest_length:.3f} m")
print(f"Peak bungee extension: {extensions.max() / rest_length:.1%}")
print(f"Steps constrained by moment-arm or extension limits: {limited_steps}/{STEPS}")
print(f"Largest torque error: {np.max(np.abs(predicted_torque - target_torque)):.2f} N·m")

fig = plt.figure(figsize=(11, 5), layout="constrained")

ax = fig.add_subplot(121, projection="polar")
ax.plot(cam_midpoints, moment_arms)
ax.set_title("Effective cam moment arm (m)")
ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)

ax = fig.add_subplot(122)
ax.plot(hip_midpoints, target_torque, "--", label="Target × 1.4")
ax.plot(hip_midpoints, predicted_torque, label="Predicted")
ax.set_xlabel("Hip bend (°)")
ax.set_ylabel("Hip torque (N·m)")
ax.grid(alpha=0.3)
ax.legend()

plt.show()
