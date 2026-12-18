"""Export ego future trajectories and the map context needed by TopoAction's semantic predicates.

Source: NAVSIM/OpenScene log pickles (2 Hz) + nuPlan maps. All geometry conventions follow the official
NAVSIM v1.1 PDM scorer so that the tokenizer-level semantics coincide with the official evaluation:

* trajectory: rear-axle poses (x, y, heading) of the next `horizon` frames in the t0 rear-axle frame,
  computed with navsim's `convert_absolute_to_relative_se2_array` (same as Scene.get_future_trajectory).
* drivable region (DAC): union of ROADBLOCK, INTERSECTION and CARPARK_AREA polygons returned by
  `get_proximal_map_objects` around the ego *center* with radius 100 m (metric_cache_processor uses 100 m,
  PDMDrivableMap.from_simulation queries these layers; the DRIVABLE_AREA layer is not queried there).
* red-light region: polygons of RED lane connectors that are on the PDM-corrected route
  (route_roadblock_correction + interior edges), using the t0 traffic-light status, as in PDMObservation.

Each exported sample stores the geometry in the t0 rear-axle frame as WKB so that predicates can be evaluated on
arbitrary candidate trajectories later.
"""
from __future__ import annotations

import functools
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from pyquaternion import Quaternion
from shapely import affinity, wkb
from shapely.geometry import Polygon
from shapely.ops import unary_union

from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import (
    convert_absolute_to_relative_se2_array,
)
from navsim.planning.simulation.planner.pdm_planner.utils.route_utils import (
    get_current_roadblock_candidates,
    route_roadblock_correction,
)

MAP_VERSION = "nuplan-maps-v1.0"
VEHICLE = get_pacifica_parameters()
_ROUTE_CACHE: Dict[tuple, List[str]] = {}


@dataclass(frozen=True)
class ExportConfig:
    map_root: str
    horizon: int = 8  # 4 s at 2 Hz (NAVSIM standard)
    dt: float = 0.5
    dt_tol: float = 0.05
    stride: int = 2
    map_radius: float = 100.0


@functools.lru_cache(maxsize=4)
def _map_api(map_root: str, city: str):
    return get_maps_api(map_root, MAP_VERSION, city)


@functools.lru_cache(maxsize=4)
def _turn_types(map_root: str, city: str) -> Dict[str, int]:
    """lane_connector fid -> turn_type_fid (nuplan LaneConnectorType: 0 straight, 1 left, 2 right, 3 u-turn).

    The nuPlan map API leaves LaneConnector.turn_type() unimplemented, so the column is read from the gpkg.
    """
    import sqlite3

    gpkg = next(Path(map_root, city).glob("*/map.gpkg"))
    with sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True) as db:
        return {str(fid): int(t) for fid, t in db.execute("select fid, turn_type_fid from lane_connectors")}


def global_pose(frame: Dict) -> np.ndarray:
    t = frame["ego2global_translation"]
    yaw = Quaternion(*frame["ego2global_rotation"]).yaw_pitch_roll[0]
    return np.array([t[0], t[1], yaw], dtype=np.float64)


def to_local_geometry(geom, origin: np.ndarray):
    """Map a global shapely geometry into the frame whose pose (x, y, yaw) is `origin`."""
    g = affinity.translate(geom, xoff=-origin[0], yoff=-origin[1])
    return affinity.rotate(g, -origin[2], origin=(0.0, 0.0), use_radians=True)


def ego_footprint(pose: np.ndarray) -> Polygon:
    """Pacifica footprint for a rear-axle pose (x, y, yaw) in any frame."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    front = VEHICLE.rear_axle_to_center + VEHICLE.length / 2.0
    rear = VEHICLE.rear_axle_to_center - VEHICLE.length / 2.0
    hw = VEHICLE.width / 2.0
    pts = [(front, hw), (front, -hw), (rear, -hw), (rear, hw)]
    return Polygon([(x + c * px - s * py, y + s * px + c * py) for px, py in pts])


def _drivable_union(map_api, origin: np.ndarray, radius: float):
    center = origin[:2] + VEHICLE.rear_axle_to_center * np.array([np.cos(origin[2]), np.sin(origin[2])])
    layers = [
        SemanticMapLayer.ROADBLOCK,
        SemanticMapLayer.ROADBLOCK_CONNECTOR,
        SemanticMapLayer.INTERSECTION,
        SemanticMapLayer.CARPARK_AREA,
    ]
    objs = map_api.get_proximal_map_objects(Point2D(*center), radius, layers)
    polys = [o.polygon for layer in (layers[0], layers[2], layers[3]) for o in objs[layer]]
    return unary_union(polys) if polys else None


def _route_lane_ids(map_api, origin: np.ndarray, roadblock_ids: List[str]) -> Optional[set]:
    if not roadblock_ids:
        return None
    blocks = {}
    for id_ in dict.fromkeys(roadblock_ids):
        block = map_api.get_map_object(id_, SemanticMapLayer.ROADBLOCK) or map_api.get_map_object(
            id_, SemanticMapLayer.ROADBLOCK_CONNECTOR
        )
        if block is not None:
            blocks[block.id] = block
    if not blocks:
        return None
    # route_roadblock_correction depends on the ego pose only through get_current_roadblock_candidates, so this key
    # reproduces the official result exactly while avoiding repeated graph searches (up to ~18 s per call).
    start, cands = get_current_roadblock_candidates(StateSE2(*origin), map_api, blocks)
    key = (map_api.map_name, tuple(blocks), start.id, tuple(c.id for c in cands))
    corrected = _ROUTE_CACHE.get(key)
    if corrected is None:
        corrected = route_roadblock_correction(StateSE2(*origin), map_api, blocks)
        if len(_ROUTE_CACHE) > 20000:
            _ROUTE_CACHE.clear()
        _ROUTE_CACHE[key] = corrected
    lane_ids = set()
    for id_ in corrected:
        block = map_api.get_map_object(id_, SemanticMapLayer.ROADBLOCK) or map_api.get_map_object(
            id_, SemanticMapLayer.ROADBLOCK_CONNECTOR
        )
        if block is not None:
            lane_ids.update(e.id for e in block.interior_edges)
    return lane_ids


def export_log(path: Path, cfg: ExportConfig, frame_sel: Optional[List[int]] = None) -> Dict:
    """Process one log pickle. Returns a dict of arrays and per-sample WKB lists plus skip counters.

    frame_sel: explicit t0 frame indices (e.g. the official navtest tokens); default = every `stride`-th frame."""
    frames = pickle.load(open(path, "rb"))
    city = frames[0]["map_location"]
    map_api = _map_api(cfg.map_root, city)
    poses = np.stack([global_pose(f) for f in frames])
    ts = np.array([f["timestamp"] for f in frames], dtype=np.int64)

    rec = {k: [] for k in (
        "token", "scene_token", "frame_idx", "timestamp", "origin", "future", "future_speed",
        "v0", "a0", "driving_command", "has_route", "drivable_wkb", "red_wkb", "red_ids", "red_turn",
        "n_red_excluded_t0",
    )}
    skips = {"time_gap": 0, "no_drivable": 0}
    n = len(frames)
    for i in (range(0, n - cfg.horizon, cfg.stride) if frame_sel is None else [j for j in frame_sel if j < n - cfg.horizon]):
        dts = np.diff(ts[i : i + cfg.horizon + 1]) / 1e6
        if np.any(np.abs(dts - cfg.dt) > cfg.dt_tol):
            skips["time_gap"] += 1
            continue
        origin = poses[i]
        future = convert_absolute_to_relative_se2_array(StateSE2(*origin), poses[i + 1 : i + cfg.horizon + 1])
        drivable = _drivable_union(map_api, origin, cfg.map_radius)
        if drivable is None:
            skips["no_drivable"] += 1
            continue

        route_lanes = _route_lane_ids(map_api, origin, list(frames[i]["roadblock_ids"]))
        red_polys, red_ids, red_turn, n_excl = [], [], [], 0
        if route_lanes is not None:
            ego0 = ego_footprint(np.zeros(3))
            for lc_id, is_red in frames[i]["traffic_lights"]:
                if not is_red or str(lc_id) not in route_lanes:
                    continue
                lc = map_api.get_map_object(str(lc_id), SemanticMapLayer.LANE_CONNECTOR)
                if lc is None:
                    continue
                poly = to_local_geometry(lc.polygon, origin)
                if poly.intersects(ego0):  # ego already inside at t0: not an applicable stop obligation
                    n_excl += 1
                    continue
                red_polys.append(wkb.dumps(poly))
                red_ids.append(str(lc_id))
                red_turn.append(_turn_types(cfg.map_root, city).get(str(lc_id), -1))

        f0 = frames[i]
        rec["token"].append(f0["token"])
        rec["scene_token"].append(f0["scene_token"])
        rec["frame_idx"].append(i)
        rec["timestamp"].append(ts[i])
        rec["origin"].append(origin)
        rec["future"].append(future.astype(np.float64))
        rec["future_speed"].append(
            [float(np.hypot(*frames[i + k]["ego_dynamic_state"][:2])) for k in range(1, cfg.horizon + 1)]
        )
        rec["v0"].append(np.asarray(f0["ego_dynamic_state"][:2], dtype=np.float64))
        rec["a0"].append(np.asarray(f0["ego_dynamic_state"][2:4], dtype=np.float64))
        rec["driving_command"].append(np.asarray(f0["driving_command"], dtype=np.int64))
        rec["has_route"].append(route_lanes is not None)
        rec["drivable_wkb"].append(wkb.dumps(to_local_geometry(drivable, origin)))
        rec["red_wkb"].append(red_polys)
        rec["red_ids"].append(red_ids)
        rec["red_turn"].append(red_turn)
        rec["n_red_excluded_t0"].append(n_excl)

    out = {"log_name": path.stem, "city": city, "n_frames": n, "skips": skips}
    for k, v in rec.items():
        if k in ("drivable_wkb", "red_wkb", "red_ids", "red_turn", "token", "scene_token"):
            out[k] = v
        else:
            out[k] = np.asarray(v)
    return out
