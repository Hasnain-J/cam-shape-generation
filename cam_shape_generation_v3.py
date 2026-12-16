from math import pi

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid, quad
from scipy.optimize import brentq

# Settings carried over from the earlier script
bend_angle = 115.0                 # degrees
cam_rotation = 360.0               # degrees
num_bungees = 2
bungee_max = 0.70                   # fractional strain
steps = 720

# Estimated inputs. Replace these with measurements where available.
body_mass_kg = 70.0
height_m = 1.75
cord_travel_mm = 200.0
bungee_pre = 0.10                   # fractional strain
peak_torque_angle_deg = 65.0        # centre of the bell component
k_shape = 3.0
tau_floor_frac = 0.15

cam_rot = cam_rotation * pi / 180
gear_ratio = cam_rotation / bend_angle
cord_travel_m = cord_travel_mm / 1000
delta_eps = bungee_max - bungee_pre
rest_length_m = cord_travel_m / delta_eps

g_accel = 9.81
trunk_mass_frac = 0.497
L_COM_hip_m = 0.30 * height_m
trunk_mass_kg = trunk_mass_frac * body_mass_kg
tau_peak_Nm = trunk_mass_kg * g_accel * L_COM_hip_m


def torque_100pct(angle_deg):
    x = np.asarray(angle_deg) / peak_torque_angle_deg
    bell = x ** (k_shape - 1) * np.exp((k_shape - 1) * (1.0 - x))
    floor_ramp = 1.0 - np.exp(-x)
    return tau_peak_Nm * (
        (1.0 - tau_floor_frac) * bell + tau_floor_frac * floor_ramp
    )


def bungee_force_per_cord(frac_ext):
    strain = min(frac_ext, bungee_max)
    return max(0.0, float(np.polyval([191.84, -368.86, 305.2, 0], strain)))


def stored_work(strain):
    """Extra energy stored in both bungees above their preloaded state."""
    work_per_metre, _ = quad(bungee_force_per_cord, bungee_pre, strain)
    return num_bungees * rest_length_m * work_per_metre


hip_deg = np.linspace(0.0, bend_angle, steps + 1)
hip_rad = np.deg2rad(hip_deg)
cam_rad = hip_rad * gear_ratio

reference_torque = torque_100pct(hip_deg)
reference_work = cumulative_trapezoid(reference_torque, hip_rad, initial=0.0)
available_work = stored_work(bungee_max)
torque_scale = available_work / reference_work[-1]
target_work = torque_scale * reference_work

# Set the two endpoints directly and solve for the strain at each interior angle.
strain = np.empty_like(hip_deg)
strain[0] = bungee_pre
strain[-1] = bungee_max

for i, work in enumerate(target_work[1:-1], start=1):
    strain[i] = brentq(
        lambda trial_strain: stored_work(trial_strain) - work,
        bungee_pre,
        bungee_max,
    )

payout = rest_length_m * (strain - bungee_pre)
effective_arm = np.diff(payout) / np.diff(cam_rad)
hip_mid_deg = (hip_deg[:-1] + hip_deg[1:]) / 2
cam_mid_rad = (cam_rad[:-1] + cam_rad[1:]) / 2

print(f"Unstretched length per bungee: {rest_length_m * 1000:.1f} mm")
print(f"Average effective arm: {cord_travel_m / cam_rot * 1000:.1f} mm")
print(f"Effective arm range: {effective_arm.min() * 1000:.1f} to "
      f"{effective_arm.max() * 1000:.1f} mm")
print(f"Energy stored above preload: {available_work:.2f} J")
print(f"Loading torque as a fraction of the reference: {torque_scale:.1%}")

fig = plt.figure(figsize=(10, 4), layout="constrained")

ax = fig.add_subplot(121, projection="polar")
ax.plot(cam_mid_rad, effective_arm * 1000)
ax.set_title("Effective cam moment arm (mm)")
ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)

ax = fig.add_subplot(122)
ax.plot(hip_deg, reference_torque, "--", label="Reference hip torque")
ax.plot(hip_mid_deg, torque_scale * torque_100pct(hip_mid_deg),
        label="Modelled bungee loading torque")
ax.set(xlabel="Hip bend (°)", ylabel="Torque (N·m)")
ax.grid(alpha=0.3)
ax.legend()

plt.show()
