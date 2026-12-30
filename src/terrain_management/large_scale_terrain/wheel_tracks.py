__author__ = "Alexey Simonov"
__copyright__ = "Copyright 2026, Technology Innovation Institute - Sole Proprietorship LLC"
__license__ = "BSD 3-Clause"

"""
Wheel tracks for the LargeScale environment.

The wheels press ruts into the high resolution DEM that the fine geometry clipmap draws, so the
tracks stay behind the rover and accumulate.  The rut depth is the static sinkage of a rigid wheel
in the Bekker pressure-sinkage model, from the wheel load that PhysX reports; a slip dependent
term can be added by the caller (terramechanics).

Only what is drawn changes: the terrain colliders are built from the DEM when the rover comes
near, they are not rebuilt when a rut is pressed.

What has been pressed is remembered per terrain block, in tenths of a millimetre, so that standing
still or driving the same line again does not dig deeper, and a wider or heavier pass does.  The
memory of a block is dropped when the block leaves the high resolution DEM (it is regenerated from
its seed when the rover comes back, without the tracks).
"""

import dataclasses
import math
from typing import Callable, Dict, List, Tuple

import numpy as np

UNIT = 1e-4  # m: the remembered depth is an int16 in units of 0.1 mm


@dataclasses.dataclass
class WheelTracksConf:
    """
    Args:
        enabled (bool): press tracks into the terrain.
        resolution (float): resolution of the high resolution DEM (m).
        block_size (int): size of a terrain block (m).
        num_blocks (int): blocks of the high resolution DEM on each side of the centre block.
        wheel_radius (float): wheel radius (m).
        wheel_width (float): wheel width (m).
        k_c (float): Bekker cohesive modulus (N/m^(n+1)).
        k_phi (float): Bekker frictional modulus (N/m^(n+2)).
        n (float): Bekker sinkage exponent.
        min_load (float): wheel loads below this leave no track (N).
        depth_scale (float): factor on the computed sinkage, e.g. to make the tracks easier to see.
        max_depth (float): the deepest rut (m).
        berm_width (float): width of the soil pushed up on each side of the rut (m). 0: none.
        berm_height_ratio (float): height of that berm as a fraction of the rut depth.
        grousers (int): number of grousers of the wheel, for the pattern along the rut. 0: smooth rut.
        grouser_depth_ratio (float): depth of the grouser marks as a fraction of the rut depth.
        refresh_interval (float): the drawn terrain is updated at most this often (s).
        delay (float): simulation time before the first track is pressed (s): the rover is still settling.
    """

    enabled: bool = False
    resolution: float = 0.025
    block_size: int = 50
    num_blocks: int = 4
    wheel_radius: float = 0.13
    wheel_width: float = 0.085
    k_c: float = 1400.0
    k_phi: float = 820000.0
    n: float = 1.0
    min_load: float = 1.0
    depth_scale: float = 1.0
    max_depth: float = 0.15
    berm_width: float = 0.025
    berm_height_ratio: float = 0.3
    grousers: int = 18
    grouser_depth_ratio: float = 0.3
    refresh_interval: float = 0.25
    delay: float = 2.0

    def __post_init__(self):
        assert self.wheel_radius > 0 and self.wheel_width > 0, "the wheel radius and width must be positive."
        assert self.k_c >= 0 and self.k_phi > 0 and 0 < self.n < 3, "invalid Bekker parameters."
        assert self.refresh_interval > 0, "refresh_interval must be positive."


class WheelTracks:
    """
    Presses wheel tracks into the high resolution DEM.
    """

    def __init__(self, settings: WheelTracksConf, to_hr_coordinates: Callable) -> None:
        """
        Args:
            settings (WheelTracksConf): settings.
            to_hr_coordinates (Callable): converts global coordinates (m) to coordinates in the high
                resolution DEM (m): MapManager.get_hr_coordinates.
        """

        self.settings = settings
        self.to_hr_coordinates = to_hr_coordinates
        self.tile_size = int(round(settings.block_size / settings.resolution))
        self.tiles: Dict[Tuple[int, int], np.ndarray] = {}
        # regions of the DEM changed since the last call of pop_dirty_regions: (i0, i1, j0, j1), end exclusive
        self.dirty: List[Tuple[int, int, int, int]] = []

    def static_sinkage(self, load: np.ndarray) -> np.ndarray:
        """
        Sinkage of a rigid wheel under a vertical load (Bekker 1969):
        z = (3 W / ((3 - n) (k_c + b k_phi) sqrt(D))) ^ (2 / (2 n + 1))

        Args:
            load (np.ndarray): wheel loads (N).

        Returns:
            np.ndarray: sinkage (m).
        """

        s = self.settings
        k = s.k_c + s.wheel_width * s.k_phi
        z = (3.0 * np.maximum(load, 0.0) / ((3.0 - s.n) * k * math.sqrt(2.0 * s.wheel_radius))) ** (
            2.0 / (2.0 * s.n + 1.0)
        )
        return z

    def stamp(
        self,
        dem: np.ndarray,
        positions: np.ndarray,
        yaws: np.ndarray,
        loads: np.ndarray,
        sinkage: np.ndarray = None,
    ) -> bool:
        """
        Presses the contact patch of every wheel into the DEM.

        Args:
            dem (np.ndarray): the high resolution DEM, changed in place.
            positions (np.ndarray): global x, y of the wheel centres (n, 2) (m).
            yaws (np.ndarray): heading of the wheels (n,) (rad).
            loads (np.ndarray): vertical wheel loads (n,) (N).
            sinkage (np.ndarray): sinkage of the wheels (n,) (m), e.g. from the wheel-soil model. If not
                given: the static sinkage under the loads, in the soil of these settings.

        Returns:
            bool: True if the DEM changed.
        """

        s = self.settings
        res = s.resolution
        depth = self.static_sinkage(loads) if sinkage is None else np.asarray(sinkage, dtype=np.float64)
        depth = np.minimum(depth * s.depth_scale, s.max_depth)
        changed = False
        # offset between a global pixel and its index in the DEM (the DEM is aligned on the block grid)
        hr = self.to_hr_coordinates((0.0, 0.0))
        offset = (int(round(hr[0] / res)), int(round(hr[1] / res)))
        pitch = 2.0 * math.pi * s.wheel_radius / s.grousers if s.grousers > 0 else 0.0
        step = res / 2.0
        for (x, y), yaw, load, z in zip(positions, yaws, loads, depth):
            if load < s.min_load or z < UNIT:
                continue
            # contact patch: as long as the chord of the wheel at depth z, at least one pixel
            half_length = max(math.sqrt(max(2.0 * s.wheel_radius * z - z * z, 0.0)), res)
            half_width = s.wheel_width / 2.0
            u = np.arange(-half_length, half_length + step / 2, step)
            v = np.arange(-half_width - s.berm_width, half_width + s.berm_width + step / 2, step)
            uu, vv = np.meshgrid(u, v, indexing="ij")
            uu, vv = uu.ravel(), vv.ravel()
            c, sn = math.cos(yaw), math.sin(yaw)
            gx = x + uu * c - vv * sn
            gy = y + uu * sn + vv * c
            # rut, with the marks of the grousers across it; the pattern is fixed on the ground
            target = np.full(uu.shape, -z)
            if pitch > 0.0:
                along = gx * c + gy * sn
                target *= 1.0 - s.grouser_depth_ratio * 0.5 * (1.0 + np.sin(2.0 * math.pi * along / pitch))
            # soil pushed up on both sides, falling to nothing at the outer edge
            outside = np.abs(vv) - half_width
            berm = outside > 0.0
            if s.berm_width > 0.0:
                target[berm] = z * s.berm_height_ratio * (1.0 - outside[berm] / s.berm_width)
            target = np.round(target / UNIT).astype(np.int32)

            px = np.floor(gx / res).astype(np.int64)
            py = np.floor(gy / res).astype(np.int64)
            # one value per pixel: the deepest
            order = np.argsort(target, kind="stable")
            px, py, target = px[order], py[order], target[order]
            _, first = np.unique(px * (1 << 32) + (py & 0xFFFFFFFF), return_index=True)
            px, py, target = px[first], py[first], target[first]

            i, j = px + offset[0], py + offset[1]
            inside = (i >= 0) & (i < dem.shape[0]) & (j >= 0) & (j < dem.shape[1])
            if not inside.any():
                continue
            px, py, target, i, j = px[inside], py[inside], target[inside], i[inside], j[inside]
            tx, ty = px // self.tile_size, py // self.tile_size
            for key in set(zip(tx.tolist(), ty.tolist())):
                m = (tx == key[0]) & (ty == key[1])
                tile = self.tiles.get(key)
                if tile is None:
                    tile = self.tiles[key] = np.zeros((self.tile_size, self.tile_size), dtype=np.int16)
                lx, ly = px[m] - key[0] * self.tile_size, py[m] - key[1] * self.tile_size
                old = tile[lx, ly].astype(np.int32)
                new = target[m]
                # a rut replaces what is shallower (also a berm); a berm only goes on untouched ground
                apply = (new < old) | ((new > 0) & (old == 0))
                if not apply.any():
                    continue
                lx, ly, new, old = lx[apply], ly[apply], new[apply], old[apply]
                ii, jj = i[m][apply], j[m][apply]
                tile[lx, ly] = new.astype(np.int16)
                dem[ii, jj] += ((new - old) * UNIT).astype(dem.dtype)
                self.dirty.append((int(ii.min()), int(ii.max()) + 1, int(jj.min()), int(jj.max()) + 1))
                changed = True
        return changed

    def pop_dirty_regions(self) -> List[Tuple[int, int, int, int]]:
        """
        Returns:
            List[Tuple[int, int, int, int]]: regions of the DEM changed since the last call, as index ranges
                (i0, i1, j0, j1), end exclusive.
        """

        dirty, self.dirty = self.dirty, []
        return dirty

    def on_shift(self, old_block: Tuple[float, float], new_block: Tuple[float, float]) -> None:
        """
        To call when the high resolution DEM was shifted to another centre block: forgets the tracks of
        the blocks that left the DEM (their terrain is generated again, without tracks, if they come back).
        The regions changed before the shift are forgotten too: the whole DEM has to be drawn again.

        Args:
            old_block (Tuple[float, float]): global coordinates of the centre block before the shift (m).
            new_block (Tuple[float, float]): global coordinates of the centre block after the shift (m).
        """

        s = self.settings
        self.dirty = []
        keep = {}
        for key, tile in self.tiles.items():
            inside = True
            for block in (old_block, new_block):
                bx, by = int(round(block[0] / s.block_size)), int(round(block[1] / s.block_size))
                if abs(key[0] - bx) > s.num_blocks or abs(key[1] - by) > s.num_blocks:
                    inside = False
            if inside:
                keep[key] = tile
        self.tiles = keep
