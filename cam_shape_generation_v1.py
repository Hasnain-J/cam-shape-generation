from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from math import pi, sqrt, radians

bungee_max = 0.7
hysteresis = 1.4
num_bungees = 2
hip_radius = 0.15
hub_range = 2*pi
bend_angle = 115
max_radius = 1.0
min_radius = 0.03

def integrate(function, a, b):
    return list(quad(function, a, b))[0]

def polynomial(x, *consts):
    out = 0
    consts = consts[::-1]
    for i, const in enumerate(consts):
        out += const * (x ** i)
    return out

def torque_curve(angle):
    return polynomial(angle, 0.00000053, -0.000101, 0.00058868, 0.587217, 0)


def polycam_energy(angle):
    return integrate(lambda theta: torque_curve(bend_angle * theta / hub_range), 0, angle)

def bungee_percent(extension):
    return polynomial(extension, -481.34, 1151, -950.92, 408.75, 0)

total_energy = hysteresis * (integrate(torque_curve, 0, bend_angle) * pi) / 180
print(total_energy)
poly_radius = (bend_angle/180) * hip_radius * (2 * pi) / hub_range
bungee_energy_mul = num_bungees * integrate(bungee_percent, 0, bungee_max)
bungee_length = total_energy / bungee_energy_mul
print(bungee_length)
bungee_extension = bungee_max * bungee_length

def bungee_force(length):
    ext = min((bungee_max * length) / bungee_extension, bungee_max)
    return num_bungees * bungee_percent(ext)

def bungee_energy(length):
    return integrate(bungee_force, 0, length)

current_length = 0
radii = []
old_r = None
steps = 720
d_theta = (2 * pi) / steps

for i in range(1, steps+1):
    angle = d_theta * i
    energy_needed = polycam_energy(angle) * hysteresis
    #print(i, energy_needed)
    def optimise(radius):
        if old_r == None:
            tmp_r = radius
        else:
            tmp_r = old_r
        d_r = radius - tmp_r
        new_length = current_length + sqrt((radius**2)) * d_theta
        #print(new_length)
        new_energy = bungee_energy(new_length)
        return (new_energy - energy_needed) ** 2
    radius = minimize_scalar(optimise, bounds=(min_radius, max_radius), method='bounded').x
    #print(optimise(radius))
    radii.append(float(radius))
    if old_r == None:
        tmp_r = radius
    else:
        tmp_r = old_r
    d_r = radius - tmp_r
    old_r = radius
    current_length += sqrt((radius**2) + ((d_r / d_theta) ** 2)) * d_theta


import matplotlib.pyplot as plt
import numpy as np

angles = [d_theta * i for i in range(1, steps + 1)]

ax = plt.subplot(111, projection='polar')
ax.plot(angles, radii, linewidth=1.5)
ax.set_title('Polycam Profile', va='bottom')
ax.set_theta_zero_location('N')
ax.set_theta_direction(-1)
plt.tight_layout()
plt.show()
