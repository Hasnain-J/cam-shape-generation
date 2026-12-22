"""Post-project cam geometry generator for the Tenacis two-cam mechanism.

The gamma-bell reference, force polynomial, constant polyester moment arm and
gearing are taken from the EES presentation (PDF p. 11). V4 adds bounded
inverse geometry and DXF export. This is an ideal fixed-exit, tangent-cord
model, not verification of the manufactured exoskeleton or a safety approval.

Install: pip install numpy scipy matplotlib ezdxf
Run: python cam_shape_generation_v4.py --out cam_output
Change P (desired peak loading torque, N m), p_theta (bell peak angle,
degrees), measured polyester travel, bungees and physical limits via CLI.
P=0 automatically uses the available bungee energy. A positive P remains
fixed; impossible requests are rejected instead of silently rescaling.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from math import pi

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq, minimize, LinearConstraint


@dataclass(frozen=True)
class Settings:
    bend_angle: float = 115.0
    cam_rotation: float = 315.0  # report: leave 45 degrees to attach the cord
    num_bungees: int = 2
    bungee_max: float = 0.70
    bungee_pre: float = 0.10  # estimate from V3; replace with measured preload
    bungee_length_mm: float = 320.0  # report, each cord's unstretched length
    cord_travel_mm: float = 200.0  # estimated polyester travel, not bungee travel
    P: float = 0.0  # requested peak loading torque in N m; 0 = energy-limited automatic
    body_mass_kg: float = 70.0
    height_m: float = 1.75
    peak_torque_angle_deg: float = 40.0
    k_shape: float = 3.0
    tau_floor_frac: float = 0.20
    profile: str = "gamma"
    hub_clearance_mm: float = 10.0  # assumed minimum solid radius; measure actual hub
    max_radius_mm: float = 85.0
    bungee_cord_radius_mm: float = 0.0  # ideal thin cable unless measured
    polyester_cord_radius_mm: float = 0.0
    min_curvature_mm: float = 1.0
    efficiency: float = 0.70  # estimate of energy RETURN fraction; not measured
    steps: int = 720
    harmonics: int = 14


# Coefficients in the working-code screenshot and V3 (force in N, strain fractional).
FORCE_POLYNOMIAL = np.poly1d([191.84, -368.86, 305.2, 0])
FORCE_INTEGRAL = np.polyint(FORCE_POLYNOMIAL)


def torque_100pct(angle_deg, s):
    """p(theta): modify this function for another nonnegative torque curve."""
    theta = np.asarray(angle_deg, dtype=float)
    g_accel = 9.81
    trunk_mass_frac = 0.497
    L_COM_hip_m = 0.30 * s.height_m
    trunk_mass_kg = trunk_mass_frac * s.body_mass_kg
    tau_peak_Nm = trunk_mass_kg * g_accel * L_COM_hip_m
    x = np.maximum(theta / s.peak_torque_angle_deg, 0.0)
    if s.profile == "sine":
        return tau_peak_Nm * np.sin(np.deg2rad(theta))
    bell = x ** (s.k_shape - 1) * np.exp((s.k_shape - 1) * (1.0 - x))
    floor_ramp = 1.0 - np.exp(-x)
    return tau_peak_Nm * ((1.0 - s.tau_floor_frac) * bell + s.tau_floor_frac * floor_ramp)


def bungee_force_per_cord(strain):
    return np.maximum(0.0, FORCE_POLYNOMIAL(strain))


def validate(s):
    if not (0 < s.bend_angle <= 180 and 0 < s.cam_rotation < 360):
        raise ValueError("Use a positive hip bend <=180 and cam sweep strictly below 360 degrees.")
    if not 0 < s.bungee_pre < s.bungee_max <= 0.70:
        raise ValueError("Use positive preload and strain within the tested polynomial range (<=0.70).")
    if min(s.bungee_length_mm, s.cord_travel_mm, s.num_bungees, s.body_mass_kg,
           s.height_m, s.peak_torque_angle_deg, s.hub_clearance_mm,
           s.min_curvature_mm) <= 0:
        raise ValueError("Lengths, mass, preload-related dimensions and curvature must be positive.")
    if not (0 <= s.tau_floor_frac <= 1 and s.k_shape > 1 and 0 < s.efficiency <= 1):
        raise ValueError("Invalid bell shape, floor or efficiency.")
    if not np.isfinite(s.P) or s.P < 0:
        raise ValueError("P must be a nonnegative peak loading torque (0 = automatic).")
    if min(s.bungee_cord_radius_mm, s.polyester_cord_radius_mm) < 0:
        raise ValueError("Cord radii cannot be negative.")
    if s.max_radius_mm <= s.hub_clearance_mm or s.steps < 180 or not 3 <= s.harmonics <= 30:
        raise ValueError("Invalid geometry bounds, resolution or harmonic count.")


def basis(phi, n, derivative=0):
    phi = np.asarray(phi)
    k = np.arange(1, n + 1)
    a = phi[:, None] * k + derivative * pi / 2
    return np.column_stack([np.ones(len(phi)) if derivative == 0 else np.zeros(len(phi)),
                            np.cos(a) * k**derivative,
                            np.sin(a) * k**derivative])


def integrated_basis(phi, n):
    """Integral of the periodic support basis from 0 to each angle (radians)."""
    p = np.asarray(phi)
    k = np.arange(1, n + 1)
    a = p[:, None] * k
    return np.column_stack([p, np.sin(a)/k, (1-np.cos(a))/k])


def solve(s=Settings(), reference_fn=None):
    """Calculate ideal energy-matched arms and fit a closed physical cam.
    Return actual predicted loading/return torque; never label it measured.
    """
    validate(s)
    cam_rot = s.cam_rotation * pi / 180
    gear_ratio = s.cam_rotation / s.bend_angle
    r_p_mm = s.cord_travel_mm / cam_rot  # exact kinematic identity for fixed payout
    polyester_radius_mm = r_p_mm - s.polyester_cord_radius_mm
    if not s.hub_clearance_mm <= polyester_radius_mm <= s.max_radius_mm:
        raise ValueError("Polyester pulley does not fit the requested hub/outer radius.")
    L0 = s.bungee_length_mm / 1000
    h_min = s.hub_clearance_mm + s.bungee_cord_radius_mm
    h_max = s.max_radius_mm + s.bungee_cord_radius_mm
    rho_min = s.min_curvature_mm + s.bungee_cord_radius_mm

    hip_deg = np.linspace(0, s.bend_angle, s.steps+1)
    hip_rad = np.deg2rad(hip_deg)
    phi = np.linspace(0, cam_rot, s.steps+1)
    fn = reference_fn or (lambda theta: torque_100pct(theta, s))
    ref = np.asarray(fn(hip_deg), dtype=float)
    if ref.shape != hip_deg.shape or not np.isfinite(ref).all() or np.any(ref < 0):
        raise ValueError("p(theta) must return one finite, nonnegative torque per angle.")
    ref_work = cumulative_trapezoid(ref, hip_rad, initial=0)
    if ref_work[-1] <= 0:
        raise ValueError("p(theta) must have positive integrated work.")

    def stored_work(e):
        return s.num_bungees * L0 * (FORCE_INTEGRAL(e)-FORCE_INTEGRAL(s.bungee_pre))

    # Same energy inversion as V3, with independent measured P and bungee length.
    available_work = stored_work(s.bungee_max)
    auto_scale = available_work / ref_work[-1]
    torque_scale = s.P / ref.max() if s.P > 0 else auto_scale
    target_work = torque_scale * ref_work
    if target_work[-1] > available_work + 1e-9:
        raise ValueError(f"P demands {target_work[-1]:.2f} J but the bungees can store "
                         f"{available_work:.2f} J; peak limit for this shape is "
                         f"{auto_scale*ref.max():.2f} N m.")
    end_strain = (s.bungee_max if s.P == 0 else
                  brentq(lambda e: stored_work(e)-min(target_work[-1],available_work),
                         s.bungee_pre,s.bungee_max))
    P_b = s.bungee_length_mm*(end_strain-s.bungee_pre)
    mean_h = P_b/cam_rot
    if not max(h_min,rho_min) <= mean_h <= h_max:
        raise ValueError("Requested peak torque requires a mean moment arm outside the geometry bounds.")
    strain = np.array([s.bungee_pre] + [
        brentq(lambda e: stored_work(e)-w, s.bungee_pre, s.bungee_max)
        for w in target_work[1:-1]] + [end_strain])
    required_arm = s.bungee_length_mm*np.diff(strain)/np.diff(phi)
    phi_mid = (phi[:-1]+phi[1:])/2

    # h(phi) is the signed distance from pivot to a tangent cable line, NOT
    # radial distance. Fit a periodic support function, keeping h>0,
    # h+h''>0, total payout and envelope dimensions within physical bounds.
    n = s.harmonics
    A = basis(phi_mid,n)
    k = np.arange(1,n+1)
    regularizer = np.diag(np.r_[0, k**4, k**4]) * 1e-5
    Q = A.T@A/len(A) + regularizer
    q = A.T@required_arm/len(A)
    objective = lambda c: 0.5*c@Q@c-q@c
    grad = lambda c: Q@c-q
    grid = np.linspace(0,2*pi,1440,endpoint=False)
    B = basis(grid,n)
    C = B+basis(grid,n,2)
    payout_row = integrated_basis(np.array([cam_rot]),n)
    constraints = [LinearConstraint(B,h_min+0.03,h_max-0.03),
                   LinearConstraint(C,rho_min+0.05,np.inf),
                   LinearConstraint(payout_row,P_b,P_b)]
    x0 = np.r_[mean_h,np.zeros(2*n)]
    result = minimize(objective,x0,jac=grad,method="SLSQP",constraints=constraints,
                      options={"maxiter":400,"ftol":1e-9})
    if not result.success:
        raise ValueError("No feasible cam fit found: "+result.message)
    coef = result.x

    # Independently verify constraints on a much finer grid before export.
    fine = np.linspace(0,2*pi,14400,endpoint=False)
    fB = basis(fine,n)
    h = fB@coef
    rho = (fB+basis(fine,n,2))@coef
    if h.min() < h_min-1e-5 or h.max() > h_max+1e-5 or rho.min() < rho_min-1e-5:
        raise ValueError("Fine-grid validation failed. Increase safety margins or change inputs.")
    payout = integrated_basis(phi,n)@coef
    if abs(payout[-1]-P_b)>1e-5 or np.any(np.diff(payout)<=0):
        raise ValueError("Payout check failed.")
    achieved_strain = s.bungee_pre+payout/s.bungee_length_mm
    if achieved_strain.max() > s.bungee_max+1e-9:
        raise ValueError("Bungee strain exceeded its limit.")
    achieved_arm = basis(phi_mid,n)@coef
    strain_mid = s.bungee_pre+(integrated_basis(phi_mid,n)@coef)/s.bungee_length_mm
    actual_torque = gear_ratio*s.num_bungees*bungee_force_per_cord(strain_mid)*achieved_arm/1000
    target_torque = np.diff(target_work)/np.diff(hip_rad)
    # Body-side equivalent torque accounts for cam/hip angular ratio.
    hip_mid_deg = (hip_deg[:-1]+hip_deg[1:])/2

    # Tangent envelope for cable leaving in a fixed world-frame direction.
    # In cam coordinates the outward normal sweeps clockwise for a positive
    # anticlockwise cam rotation. Coordinates are reflected accordingly.
    # h is the cord centreline; the solid surface is the inward parallel curve.
    # Use a dense closed polygon, no repeated last vertex.
    angles = np.linspace(0,2*pi,1440,endpoint=False)
    solid_h = basis(angles,n)@coef-s.bungee_cord_radius_mm
    hp = basis(angles,n,1)@coef
    x = solid_h*np.cos(angles)-hp*np.sin(angles)
    y = -(solid_h*np.sin(angles)+hp*np.cos(angles))
    xy = np.column_stack([x,y])
    r = np.linalg.norm(xy,axis=1)
    edge = np.roll(xy,-1,axis=0)-xy
    turns = edge[:,0]*np.roll(edge,-1,axis=0)[:,1]-edge[:,1]*np.roll(edge,-1,axis=0)[:,0]
    if np.any(turns>=0) or np.any(np.linalg.norm(edge,axis=1)<=1e-8):
        raise ValueError("Export outline is not a simple strictly convex closed polygon.")
    if r.max()>s.max_radius_mm+1e-5 or r.min()<s.hub_clearance_mm-1e-5:
        raise ValueError("Export outline violates physical radius limits.")
    # Actual polygon supporting distances must reproduce fitted tangent arms.
    normals = np.column_stack([np.cos(phi_mid),-np.sin(phi_mid)])
    projected_arm = (normals@xy.T).max(axis=1)+s.bungee_cord_radius_mm
    if np.max(np.abs(projected_arm-achieved_arm))>0.02:
        raise ValueError("DXF sampling too coarse for the requested profile.")
    return dict(settings=s,xy=xy,polyester_radius_mm=polyester_radius_mm,
                polyester_arm_mm=r_p_mm,hip_mid_deg=hip_mid_deg,phi_mid=phi_mid,
                target_arm_mm=required_arm,actual_arm_mm=achieved_arm,
                target_torque=target_torque,loading_torque=actual_torque,
                return_torque=s.efficiency*actual_torque,torque_scale=torque_scale,
                achieved_strain=achieved_strain,available_work=available_work,
                stored_energy=float(stored_work(achieved_strain[-1])),
                bungee_payout_mm=P_b,profile_error_nm=np.sqrt(np.mean((actual_torque-target_torque)**2)),
                max_profile_error_nm=np.max(np.abs(actual_torque-target_torque)),
                max_radius_mm=r.max(),min_radius_mm=r.min(),
                min_curvature_mm=rho.min()-s.bungee_cord_radius_mm,
                polygon_error_mm=np.max(np.abs(projected_arm-achieved_arm)))


def write_outputs(result,out,show=False):
    import ezdxf
    import matplotlib.pyplot as plt
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    doc=ezdxf.new("R2010",units=4) # millimetres
    doc.modelspace().add_lwpolyline(result["xy"].tolist(), close=True)
    doc.saveas(out/"bungee_cam.dxf")
    doc2=ezdxf.new("R2010",units=4)
    doc2.modelspace().add_circle((0,0),result["polyester_radius_mm"])
    doc2.saveas(out/"polyester_cam.dxf")
    for path in (out/"bungee_cam.dxf",out/"polyester_cam.dxf"):
        audit=ezdxf.readfile(path).audit()
        if audit.errors or audit.fixes:
            raise ValueError(f"DXF validation failed for {path.name}: {audit.errors}, {audit.fixes}")
    xx=result["xy"]
    closed=np.vstack((xx,xx[0]))
    fig, axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    axes[0].plot(*closed.T,label="Solid bungee cam")
    axes[0].add_patch(plt.Circle((0,0),result["polyester_radius_mm"],fill=False,linestyle="--",label="Polyester cam"))
    axes[0].set(aspect="equal",xlabel="x (mm)",ylabel="y (mm)",title="Closed physical outline")
    axes[0].legend()
    axes[1].plot(np.rad2deg(result["phi_mid"]),result["target_arm_mm"],"--",label="Required")
    axes[1].plot(np.rad2deg(result["phi_mid"]),result["actual_arm_mm"],label="Feasible")
    axes[1].set(xlabel="Cam rotation (°)",ylabel="Moment arm (mm)")
    axes[1].legend()
    axes[2].plot(result["hip_mid_deg"],result["target_torque"],"--",label="Energy-scaled target")
    axes[2].plot(result["hip_mid_deg"],result["loading_torque"],label="Predicted loading")
    axes[2].plot(result["hip_mid_deg"],result["return_torque"],label="Estimated return")
    axes[2].set(xlabel="Hip bend (°)",ylabel="Torque (N·m)")
    axes[2].legend()
    for ax in axes: ax.grid(alpha=.3)
    fig.savefig(out/"cam_profile.png",dpi=180)
    if show: plt.show()
    plt.close(fig)
    data=np.column_stack([result[k] for k in ("hip_mid_deg","phi_mid","target_arm_mm","actual_arm_mm","target_torque","loading_torque","return_torque")])
    np.savetxt(out/"cam_profile.csv",data,delimiter=",",comments="",header="hip_deg,cam_rad,target_arm_mm,actual_arm_mm,target_torque_Nm,loading_torque_Nm,estimated_return_Nm")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",default="cam_output")
    p.add_argument("--show",action="store_true")
    for name,default in vars(Settings()).items():
        kwargs={"default":default,"type":type(default)}
        if name=="profile": kwargs["choices"]=["gamma","sine"]
        flags=["--"+name.replace("_","-")]
        if name=="P": flags.append("--peak-torque")
        if name=="peak_torque_angle_deg": flags.append("--p-theta")
        p.add_argument(*flags,**kwargs)
    a=p.parse_args()
    s=Settings(**{k:getattr(a,k) for k in vars(Settings())})
    try:
        r=solve(s)
        write_outputs(r,a.out,a.show)
    except ValueError as e:
        p.error(str(e))
    print(f"Polyester arm: {r['polyester_arm_mm']:.3f} mm")
    print(f"Bungee payout: {r['bungee_payout_mm']:.3f} mm; strain: {r['achieved_strain'][-1]:.1%}")
    print(f"Stored energy above preload: {r['stored_energy']:.3f} J of {r['available_work']:.3f} J available")
    print(f"Reference scale factor: {r['torque_scale']:.1%}")
    print(f"Predicted peak loading: {r['loading_torque'].max():.3f} N m; estimated return peak: {r['return_torque'].max():.3f} N m")
    print(f"Target vs loading RMSE: {r['profile_error_nm']:.3f} N m; max error: {r['max_profile_error_nm']:.3f} N m")
    print(f"Cam solid radii: {r['min_radius_mm']:.3f} to {r['max_radius_mm']:.3f} mm; minimum curvature radius: {r['min_curvature_mm']:.3f} mm")
    print(f"DXF vs analytic tangent error: {r['polygon_error_mm']:.5f} mm.")
    print("Saved closed DXFs, plotted profile and CSV. Verify actual cord routing, attachment and loads before fabrication.")


if __name__=="__main__":
    main()
