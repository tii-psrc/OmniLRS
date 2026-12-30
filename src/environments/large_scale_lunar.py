__author__ = "Antoine Richard, Aleksa Stanivuk"
__maintainer__ = "Louis Burtz"
__email__ = "ljburtz@jaops.com"

import os
from typing import Dict, Tuple

import numpy as np
from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation as SSTR

from src.configurations.environments import LargeScaleTerrainConf
from src.configurations.simulator_mode_enum import SimulatorMode
from src.configurations.stellar_engine_confs import StellarEngineConf, SunConf
from src.environments.base_env import BaseEnv
from src.environments.monitoring_cameras_manager import MonitoringCamerasManager
from src.environments.static_assets_manager import StaticAssetsManager
from src.environments.stellar_engine_env_mixin import StellarEngineEnvMixin
from src.physics.wheel_soil_model import TerrainSoil, WheelSoilConf, WheelSoilModel
from src.robots.robot import RobotManager
from src.terrain_management.large_scale_terrain_manager import LargeScaleTerrainManager


class LargeScaleController(BaseEnv, StellarEngineEnvMixin):
    """
    This class is used to control the environment's interactive elements.
    """

    def __init__(
        self,
        mode: SimulatorMode = SimulatorMode.ROS2,
        large_scale_terrain: LargeScaleTerrainConf = None,
        stellar_engine_settings: StellarEngineConf = None,
        sun_settings: SunConf = None,
        is_simulation_alive: callable = lambda: True,
        close_simulation: callable = lambda: None,
        static_assets_settings: Dict = None,
        monitoring_cameras_settings: Dict = None,
        **kwargs,
    ) -> None:
        """
        Initializes the env controller. This class is used to control the env interactive elements.
        Including:
            - Sun position, intensity, radius, color.

        Args:
            env_settings (LargeScaleTerrainConf): The settings of the lab.
            stellar_engine_settings (StellarEngineConf): The settings of the stellar engine.
            sun_settings (SunConf): The settings of the sun.
            is_simulation_alive (callable): function to check if the simulation is alive.
            **kwargs: Arbitrary keyword arguments.
        """

        super().__init__(mode, **kwargs)
        self.scene_name = "/LargeScaleLunar"
        self.stage_settings = large_scale_terrain
        self.wheel_soil_conf = WheelSoilConf(**(large_scale_terrain.terramechanics or {}))
        self.wheel_soil = None
        self.terrain_soil = None
        self.is_simulation_alive = is_simulation_alive
        self.close_simulation = close_simulation

        if static_assets_settings:
            self.SAM = StaticAssetsManager(static_assets_settings)

        if monitoring_cameras_settings and monitoring_cameras_settings["enabled"]:
            self.MCM = MonitoringCamerasManager(self._mode, monitoring_cameras_settings)

        self._sun_settings = sun_settings
        self.init_stellar_engine(stage_settings=self.stage_settings, stellar_engine_settings=stellar_engine_settings)

    def build_scene(self) -> None:
        """
        Builds the scene.
        """

        # Creates an empty xform with the name lunaryard
        self.stage.DefinePrim(self.scene_name, "Xform")

        self.create_sun(self._sun_settings)
        self.create_earth()

    def update(self) -> None:
        """
        Updates the environment.
        """

        # print position of prim to track
        p, _ = self.pose_tracker()
        self.LSTM.update_visual_mesh((p[0], p[1]))

    # ==============================================================================
    # Wheels on regolith: tracks and wheel-soil forces
    # ==============================================================================

    @property
    def wheels_enabled(self) -> bool:
        """True if the wheels need update_wheels() every physics step (tracks or wheel-soil forces)."""
        return self.LSTM.wheel_tracks is not None or self.wheel_soil_conf.enabled

    @property
    def wheels_delay(self) -> float:
        """Simulation time before the first update_wheels(): the robot is still settling (s)."""
        return self.LSTM.wheel_tracks_cfg.delay

    def add_robot_manager(self, robotManager: RobotManager) -> None:
        """
        Adds the robot manager to the environment.

        Args:
            robotManager (RobotManager): The robot manager to be added.
        """

        super().add_robot_manager(robotManager)
        self.pose_tracker = self.robotManager.robot.get_pose  # is later called as a function, thus now does not have ()
        if self.wheel_soil_conf.enabled:
            self._set_wheel_contact_friction(self.wheel_soil_conf.wheel_friction)

    def _set_wheel_contact_friction(self, friction: float) -> None:
        """
        The wheel-soil model supplies the forces in the ground plane: the PhysX contacts of the wheels (the
        robot's target links) only carry the load, with this friction whatever the other body is made of.
        """

        material_path = "/World/Looks/wheel_soil_contact"
        material = UsdShade.Material.Define(self.stage, material_path)
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(friction)
        api.CreateDynamicFrictionAttr(friction)
        api.CreateRestitutionAttr(0.0)
        physx_api = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        physx_api.CreateFrictionCombineModeAttr("min")
        physx_api.CreateRestitutionCombineModeAttr("min")
        rrg = self.robotManager.robot_RG
        for link in rrg.target_links:
            link_prim = self.stage.GetPrimAtPath(os.path.join(rrg.root_path, rrg.robot_name, link))
            for prim in Usd.PrimRange(link_prim):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                        material, UsdShade.Tokens.strongerThanDescendants, "physics"
                    )

    def update_wheels(self, dt: float) -> None:
        """
        To call every physics step: applies the forces of the soil on the robot's wheels (its target links)
        and presses their tracks into the terrain.

        Args:
            dt (float): the physics time step (s).
        """

        rrg = self.robotManager.robot_RG
        if rrg is None or rrg.links is None:
            return
        positions, orientations = rrg.get_pose()  # orientations: (w, x, y, z), without the spin of the wheels
        contact_forces = rrg.get_net_contact_forces()
        n = len(positions)
        if n == 0 or len(contact_forces) != n:
            return
        rotations = SSTR.from_quat(orientations[:, [1, 2, 3, 0]])
        axle = rotations.apply([0.0, 1.0, 0.0])
        # The surface the wheel stands on: normal along the contact force (the contact is frictionless when the
        # wheel-soil model is on), so that a wheel also pulls itself up a rock or a crater wall. Without a
        # contact: the wheel's own "up".
        loads = np.linalg.norm(contact_forces, axis=1)
        up = np.cross(rotations.apply([1.0, 0.0, 0.0]), axle)
        touching = loads > 1e-3
        normal = np.where(touching[:, None], contact_forces / np.maximum(loads, 1e-9)[:, None], up)
        normal = np.where((np.einsum("ij,ij->i", normal, up) > 0.2)[:, None], normal, up)
        heading = np.cross(axle, normal)
        heading /= np.linalg.norm(heading, axis=1, keepdims=True)
        side = np.cross(normal, heading)
        yaws = np.arctan2(heading[:, 1], heading[:, 0])
        sinkage = None

        if self.wheel_soil_conf.enabled:
            if self.wheel_soil is None or len(self.wheel_soil.sinkage) != n:
                self.wheel_soil = WheelSoilModel(self.wheel_soil_conf, n)
                self.terrain_soil = TerrainSoil(self.wheel_soil_conf.terrain, self.get_terrain_height)
            radius = self.wheel_soil_conf.wheel_radius
            linear, angular = rrg.get_velocities()
            softness = np.array([self.terrain_soil.factor(p[0], p[1]) for p in positions])
            forward, lateral = self.wheel_soil.step(
                loads,
                np.einsum("ij,ij->i", linear, heading),
                np.einsum("ij,ij->i", linear, side),
                radius * np.einsum("ij,ij->i", angular, axle),
                softness,
                dt,
            )
            forces = forward[:, None] * heading + lateral[:, None] * side
            # at the contact point, in the world frame: the force also turns the wheel and leans the rover
            rrg.links.apply_forces_and_torques_at_pos(
                forces=forces.astype(np.float32),
                positions=(positions - radius * normal).astype(np.float32),
                local_frame=False,
            )
            sinkage = self.wheel_soil.sinkage

        self.LSTM.press_wheel_tracks(positions[:, :2], yaws, loads, dt, sinkage)

    def get_wheel_states(self) -> np.ndarray:
        """
        Returns:
            np.ndarray: slip, sinkage (m) and soil stiffness factor of every wheel, (3, n). Empty without
                the wheel-soil model.
        """

        if self.wheel_soil is None:
            return np.zeros((3, 0))
        return np.stack([self.wheel_soil.slip, self.wheel_soil.sinkage, self.wheel_soil.softness])

    def monitor_thread_is_alive(self) -> None:
        return self.LSTM.map_manager.hr_dem_gen.monitor_thread.thread.is_alive()

    def monitor_caught_ctrl_c(self) -> bool:
        # The terrain ThreadMonitor handles SIGINT itself: it shuts the workers down, then its thread exits.
        return self.LSTM.map_manager.hr_dem_gen.monitor_thread.ctrl_c

    def get_wait_for_threads(self) -> None:
        return [self.LSTM.map_manager.hr_dem_gen.monitor_thread.thread.join]

    def load(self) -> None:
        """
        Loads the lab interactive elements in the stage.
        Creates the instancer for the rocks, and generates the terrain.
        """

        self.build_scene()
        # Instantiates the terrain manager
        self.LSTM = LargeScaleTerrainManager(
            self.stage_settings,
            is_simulation_alive=self.is_simulation_alive,
            close_simulation=self.close_simulation,
        )
        self.LSTM.build()
        # Sets the sun using the stellar engine if enabled
        if self.enable_stellar_engine:
            self.SE.set_lat_lon(*self.LSTM.get_lat_lon())

        if self.SAM:
            self.SAM.spawn(get_height_func=self.get_terrain_height)

        if self.MCM:
            self.MCM.spawn(get_height_func=self.get_terrain_height)

    # ==============================================================================
    # Terrain info
    # ==============================================================================

    def get_terrain_height(self, position: Tuple[float, float]) -> float:
        """
        Returns the terrain height at a local (x, y) position.

        Args:
            position (Tuple[float, float]): the (x, y) position in meters.
        """

        return self.LSTM.get_height_local(position)

    def get_height_and_normal(
        self, position: Tuple[float, float, float]
    ) -> Tuple[float, Tuple[float, float, float, float]]:
        """
        Gets the height and normal of the terrain at a given position.

        Args:
            position (Tuple[float,float,float]): The position in meters.

        Returns:
            Tuple[float, Tuple[float,float,float,float]]: The height and normal of the terrain at the given position.
                                                          (height, (x,y,z,w))
        """

        normal_vector = self.LSTM.get_normal_local(position)
        heading_vector = np.array([1.0, 0.0, 0.0])
        heading_vector = heading_vector / np.linalg.norm(heading_vector)
        heading_vector = np.cross(normal_vector, heading_vector)
        heading_vector = heading_vector / np.linalg.norm(heading_vector)
        heading_vector_2 = np.cross(normal_vector, heading_vector)
        RNorm = np.array([heading_vector, heading_vector_2, normal_vector]).T
        RM = SSTR.from_matrix(RNorm)

        return (self.LSTM.get_height_local(position), RM.as_quat())
