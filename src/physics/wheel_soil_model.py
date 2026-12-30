__author__ = "Alexey Simonov"
__copyright__ = "Copyright 2026, Technology Innovation Institute - Sole Proprietorship LLC"
__license__ = "BSD 3-Clause"

"""
Wheel-soil forces for rigid wheels on loose regolith: slip, sinkage and getting stuck.

A semi-empirical model in the classical terramechanics form, evaluated per wheel and per physics
step from what PhysX reports (wheel load, velocities).  The contact itself stays a rigid,
frictionless PhysX contact that carries the load; this model supplies the forces in the ground plane.

  sinkage      Bekker: static sinkage of a rigid wheel from its load, z0.  It grows with slip
               (the wheel digs): z = z0 (1 + slip_sinkage * |slip|), reached with a time constant.
  traction     Janosi-Hanamoto: the soil under the contact patch shears,
               F = (A c + W tan(phi)) (1 - exp(-j / K)), j = shear displacement = slip * contact length.
               Longitudinal and lateral slip share this one force (it points against the slip velocity).
  resistance   compaction resistance of making the rut: R = b k z^(n+1) / (n + 1), against the motion.

The rover gets stuck where the resistance of the rut it digs exceeds the traction the soil can give:
more slip means more sinkage, more sinkage more resistance, more resistance more slip.

Soil softness varies with the terrain (TerrainSoil): firm on the plains, looser on convex ground
(crater rims), loose on slopes (crater walls) and loosest in concave ground at the foot of slopes.

Needs numpy only: run this file to see the steady slip it gives on slopes, without Isaac Sim.
"""

import dataclasses
import math
from typing import Callable, Tuple

import numpy as np


@dataclasses.dataclass
class SoilConf:
    """
    Soil of the inter-crater plains, and how the looser soils differ from it.
    Defaults: Lunar Sourcebook (Carrier et al. 1991) table 9.14 for the plains; the loose state is
    the Boeing/LRV soil "A1".

    Args:
        k_c (float): Bekker cohesive modulus (N/m^(n+1)).
        k_phi (float): Bekker frictional modulus (N/m^(n+2)).
        n (float): Bekker sinkage exponent.
        cohesion (float): wheel-soil cohesion on firm soil (Pa).
        friction_angle (float): wheel-soil friction angle on firm soil (deg).
        shear_modulus (float): Janosi-Hanamoto shear deformation modulus K on firm soil (m).
        loose_cohesion (float): the same three for loose soil, used where softness <= loose_softness
        loose_friction_angle (float): ...
        loose_shear_modulus (float): ...
        loose_softness (float): stiffness factor at and below which the soil is "loose".
        slip_sinkage (float): sinkage grows by this fraction of the static sinkage at 100 % slip.
        sinkage_time (float): time constant with which the sinkage follows (s).
        max_sinkage (float): the deepest a wheel can dig (m).
    """

    k_c: float = 1400.0
    k_phi: float = 820000.0
    n: float = 1.0
    cohesion: float = 170.0
    friction_angle: float = 35.0
    shear_modulus: float = 0.018
    loose_cohesion: float = 0.0
    loose_friction_angle: float = 31.0
    loose_shear_modulus: float = 0.025
    loose_softness: float = 0.25
    slip_sinkage: float = 0.5
    sinkage_time: float = 0.5
    max_sinkage: float = 0.12


@dataclasses.dataclass
class TerrainSoilConf:
    """
    Stiffness of the soil as a factor on the Bekker moduli of the plains, from the shape of the
    terrain around the wheel.  Factors from measured sinkage ratios (isaac/docs of luna2,
    regolith_terramechanics.md): rims of small craters 0.44, soft rims and inner walls 0.25,
    foot of an inner wall 0.1.

    Args:
        baseline (float): distance over which slope and curvature are measured (m).
        flat_slope (float): up to this slope the soil is that of the plains (deg).
        wall_slope (float): from this slope on it is that of a crater wall (deg).
        wall_factor (float): stiffness factor on walls.
        rim_curvature (float): convex curvature from which the ground counts as a rim (1/m).
        rim_factor (float): stiffness factor on rims.
        toe_curvature (float): concave curvature from which the ground counts as the foot of a slope (1/m).
        toe_slope (float): ... if the slope is also at least this (deg).
        toe_factor (float): stiffness factor at the foot of slopes.
        uniform_factor (float): if set (> 0), use this factor everywhere instead (for tests and demos).
    """

    baseline: float = 0.5
    flat_slope: float = 5.0
    wall_slope: float = 15.0
    wall_factor: float = 0.25
    rim_curvature: float = 0.15
    rim_factor: float = 0.44
    toe_curvature: float = 0.15
    toe_slope: float = 4.0
    toe_factor: float = 0.1
    uniform_factor: float = 0.0


@dataclasses.dataclass
class WheelSoilConf:
    """
    Args:
        enabled (bool): apply the model.
        wheel_radius (float): wheel radius (m).
        wheel_width (float): wheel width (m).
        min_load (float): below this wheel load there is no contact (N).
        min_speed (float): speed below which slip is measured against this speed instead of the wheel's
            own (m/s). Keeps the forces finite and the rover (almost) still when it stands on a slope.
        wheel_friction (float): friction left to the PhysX contact of the wheels.
        soil (dict): SoilConf.
        terrain (dict): TerrainSoilConf.
    """

    enabled: bool = False
    wheel_radius: float = 0.13
    wheel_width: float = 0.085
    min_load: float = 0.5
    min_speed: float = 0.05
    wheel_friction: float = 0.0
    soil: SoilConf = dataclasses.field(default_factory=dict)
    terrain: TerrainSoilConf = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.soil, dict):
            self.soil = SoilConf(**self.soil)
        if isinstance(self.terrain, dict):
            self.terrain = TerrainSoilConf(**self.terrain)
        assert self.wheel_radius > 0 and self.wheel_width > 0, "the wheel radius and width must be positive."
        assert self.min_speed > 0, "min_speed must be positive."


class TerrainSoil:
    """
    Soil stiffness factor from the shape of the terrain.
    """

    def __init__(self, settings: TerrainSoilConf, get_height: Callable) -> None:
        """
        Args:
            settings (TerrainSoilConf): settings.
            get_height (Callable): terrain height at a position (x, y) (m).
        """

        self.settings = settings
        self.get_height = get_height

    def shape(self, x: float, y: float) -> Tuple[float, float]:
        """
        Returns:
            Tuple[float, float]: slope (deg) and curvature (1/m, positive: concave) of the terrain at x, y.
        """

        d = self.settings.baseline
        h0 = self.get_height((x, y))
        hxp, hxm = self.get_height((x + d, y)), self.get_height((x - d, y))
        hyp, hym = self.get_height((x, y + d)), self.get_height((x, y - d))
        slope = math.degrees(math.atan(math.hypot(hxp - hxm, hyp - hym) / (2.0 * d)))
        curvature = (hxp + hxm + hyp + hym - 4.0 * h0) / (d * d)
        return slope, curvature

    def factor(self, x: float, y: float) -> float:
        """
        Returns:
            float: factor on the Bekker moduli of the plains at x, y (1: plains, smaller: softer).
        """

        s = self.settings
        if s.uniform_factor > 0.0:
            return s.uniform_factor
        slope, curvature = self.shape(x, y)
        # plains -> wall with the slope
        t = min(max((slope - s.flat_slope) / max(s.wall_slope - s.flat_slope, 1e-6), 0.0), 1.0)
        factor = 1.0 + t * (s.wall_factor - 1.0)
        # convex: rim
        if curvature < 0.0:
            t = min(-curvature / s.rim_curvature, 1.0)
            factor = min(factor, 1.0 + t * (s.rim_factor - 1.0))
        # concave on a slope: the foot of a wall
        elif slope >= s.toe_slope:
            t = min(curvature / s.toe_curvature, 1.0)
            factor = min(factor, 1.0 + t * (s.toe_factor - 1.0))
        return factor


class WheelSoilModel:
    """
    Forces of the soil on the wheels.
    """

    def __init__(self, settings: WheelSoilConf, num_wheels: int) -> None:
        self.settings = settings
        self.sinkage = np.zeros(num_wheels)
        self.slip = np.zeros(num_wheels)
        self.softness = np.ones(num_wheels)

    def reset(self) -> None:
        self.sinkage[:] = 0.0
        self.slip[:] = 0.0

    def static_sinkage(self, load: np.ndarray, softness: np.ndarray) -> np.ndarray:
        """
        Sinkage of a rigid wheel under a vertical load (Bekker):
        z = (3 W / ((3 - n) (k_c + b k_phi) sqrt(D))) ^ (2 / (2 n + 1))
        """

        s, soil = self.settings, self.settings.soil
        k = (soil.k_c + s.wheel_width * soil.k_phi) * softness
        return (3.0 * np.maximum(load, 0.0) / ((3.0 - soil.n) * k * math.sqrt(2.0 * s.wheel_radius))) ** (
            2.0 / (2.0 * soil.n + 1.0)
        )

    def step(
        self,
        load: np.ndarray,
        forward_speed: np.ndarray,
        lateral_speed: np.ndarray,
        wheel_speed: np.ndarray,
        softness: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Args:
            load (np.ndarray): normal load of the wheels (n,) (N).
            forward_speed (np.ndarray): speed of the wheel centres along their heading (n,) (m/s).
            lateral_speed (np.ndarray): speed of the wheel centres along their axle (n,) (m/s).
            wheel_speed (np.ndarray): rim speed of the wheels, radius * angular velocity (n,) (m/s).
            softness (np.ndarray): soil stiffness factor under the wheels (n,).
            dt (float): time step (s).

        Returns:
            Tuple[np.ndarray, np.ndarray]: force on each wheel along its heading and along its axle, applied
                at the contact point (n,) (N).
        """

        s, soil = self.settings, self.settings.soil
        contact = load >= s.min_load
        self.softness = softness

        slip_speed = wheel_speed - forward_speed
        reference = np.maximum(np.maximum(np.abs(wheel_speed), np.abs(forward_speed)), s.min_speed)
        slip = slip_speed / reference
        self.slip = np.where(contact, slip, 0.0)

        # sinkage, growing with slip
        target = self.static_sinkage(load, softness) * (1.0 + soil.slip_sinkage * np.minimum(np.abs(slip), 1.0))
        target = np.where(contact, np.minimum(target, soil.max_sinkage), 0.0)
        self.sinkage += (target - self.sinkage) * min(dt / soil.sinkage_time, 1.0)
        z = np.minimum(self.sinkage, s.wheel_radius * 0.9)

        # loose soil has less cohesion and friction and shears further before it holds
        loose = np.clip((1.0 - softness) / (1.0 - soil.loose_softness), 0.0, 1.0)
        cohesion = soil.cohesion + loose * (soil.loose_cohesion - soil.cohesion)
        tan_phi = np.tan(np.radians(soil.friction_angle + loose * (soil.loose_friction_angle - soil.friction_angle)))
        shear_modulus = soil.shear_modulus + loose * (soil.loose_shear_modulus - soil.shear_modulus)

        # traction: shear of the soil under the contact patch, against the slip velocity
        length = np.sqrt(np.maximum(2.0 * s.wheel_radius * z - z * z, 0.0))
        strength = s.wheel_width * length * cohesion + load * tan_phi
        slip_norm = np.hypot(slip_speed, lateral_speed)
        shear = slip_norm * length / reference
        traction = strength * (1.0 - np.exp(-shear / shear_modulus))
        direction = 1.0 / np.maximum(slip_norm, 1e-9)
        forward = traction * slip_speed * direction
        lateral = -traction * lateral_speed * direction

        # compaction resistance of the rut, against the motion
        k = (soil.k_c / s.wheel_width + soil.k_phi) * softness
        resistance = s.wheel_width * k * z ** (soil.n + 1.0) / (soil.n + 1.0)
        forward -= resistance * np.tanh(forward_speed / s.min_speed)

        return np.where(contact, forward, 0.0), np.where(contact, lateral, 0.0)


def steady_slip(settings: WheelSoilConf, load: float, softness: float, slope_deg: float = 0.0, speed: float = 0.3):
    """
    Slip at which a wheel driven at a rim speed climbs a slope steadily, for checking the model against
    what rovers did on the Moon.  Returns None if no slip gives enough traction: the wheel is stuck.
    """

    for slip in np.linspace(0.0, 0.999, 1000):
        model = WheelSoilModel(settings, 1)
        normal = np.array([load * math.cos(math.radians(slope_deg))])
        v = speed * (1.0 - slip)
        for _ in range(200):
            forward, _ = model.step(normal, np.array([v]), np.zeros(1), np.array([speed]), np.array([softness]), 0.05)
        if forward[0] >= load * math.sin(math.radians(slope_deg)):
            return float(slip), float(model.sinkage[0])
    return None


if __name__ == "__main__":
    conf = WheelSoilConf(enabled=True)
    print("13 N wheel, r 0.13 m, b 0.085 m; steady slip and sinkage, or stuck")
    print("slope   plain (1.0)      rim (0.44)       wall (0.25)      toe (0.1)")
    for slope in (0, 5, 10, 15, 20, 25):
        row = f"{slope:3d}   "
        for softness in (1.0, 0.44, 0.25, 0.1):
            r = steady_slip(conf, 13.0, softness, slope)
            row += "  stuck          " if r is None else f"  {100 * r[0]:3.0f} % {1000 * r[1]:4.0f} mm  "
        print(row)
