from collections import defaultdict
import time
import numpy as np

from typing import Optional, Union, Iterable, List, Dict, Tuple, Any, Set

import numpy as np
from dm_control import mjcf
from mojo import Mojo
from mojo.elements import Body, MujocoElement, Geom, Camera, Joint, Site
from roboeval.const import HandSide  # LEFT / RIGHT enums
from roboeval.utils.physics_utils import get_colliders   # returns list[Geom]
from roboeval.robots.robot import Robot

_DEFAULT_COLLISION_MARGIN: float = 1e-8


class MetricRolloutEval:
    """
    Generic rollout‑metric recorder.

    1)  self._metric_init(...)      (once in _initialize_env or _on_reset)
    2)  self._metric_step()         (call every _on_step)
    3)  self._metric_finalize(...)  (at episode end, get dict of metrics)
    """

    # ──────────────────────── INITIALISE ────────────────────────────
    def _metric_init(
        self,
        *,
        track_vel_sync: bool = False, # <- track gripper actuator speeds
        track_vertical_sync: bool = False, # <- track gripper wrist height
        track_slippage: bool = False, # <- track gripper slip
        slip_objects: Optional[list] = None,   # <- plain list or single obj,
        slip_sample_window: int = 20,          # <- number of frames to check
        track_collisions: bool = False,  # <- track collisions
        robot: Robot = None # <- robot instance
    ):
        """
        slip_objects  – list of Prop instances to watch for grip loss.
                        If you pass a single object, it will be wrapped in a list.
        """
        self._metrics = defaultdict(float)
        self.start_time = time.time()

        self._track_vel   = track_vel_sync
        self._track_vert  = track_vertical_sync
        self._track_slip  = track_slippage
        
        self._slip_window  = max(1, slip_sample_window)
        
        self._track_collisions = track_collisions

        # normalise slip_objects into a list
        if slip_objects is None:
            self._slip_objs: list = []
        elif isinstance(slip_objects, list):
            self._slip_objs = slip_objects
        else:
            self._slip_objs = [slip_objects]
            
        # ------------ collision bookkeeping ------------------------
        if self._track_collisions and robot is not None:
            self._robot = robot
            self._cache_geoms()                         # fills the ID sets below
            self._env_collision_cnt = 0
            self._self_collision_cnt = 0
            self._past_scene_contacts: Set[int] = set()  # tracked scene geoms
            self._past_robot_contacts: Set[Tuple[int,int]] = set()  # tracked robot geoms

            
        # accumulators
        self._sum_vel_err = 0.0
        self._n_vel = 0
        self._sum_z_err = 0.0
        self._n_z = 0

        # sampled state for slip logic
        self._prev_state: Dict[Tuple[Any, HandSide], Tuple[bool, float]] = {}
        for obj in self._slip_objs:
            for side, grip in self.robot.grippers.items():
                self._prev_state[(obj, side)] = (
                    grip.is_holding_object(obj),
                    grip.qpos
                )
        
        self._frame = 0
        self._metrics_slip_count = 0
        self._slip_count_per_object = {
            f"object_{idx + 1}": 0 for idx, o in enumerate(self._slip_objs)
        }
        
        # task-stage flags
        self._stage_flags : Dict[int, bool] = defaultdict(bool)


    # ────────────────────────── PER‑STEP ───────────────────────────
    def _metric_step(self):
        # velocity sync (compare arm actuator speeds)
        if self._track_vel and self.robot._multiarm:
            lv = self._arm_speed_norm(self.robot._arms[HandSide.LEFT].qvel)
            rv = self._arm_speed_norm(self.robot._arms[HandSide.RIGHT].qvel)
            self._sum_vel_err += abs(lv - rv)
            self._n_vel += 1

        # vertical alignment of wrists
        if self._track_vert and self.robot._multiarm:
            lz = self.robot.grippers[HandSide.LEFT].wrist_position[2]
            rz = self.robot.grippers[HandSide.RIGHT].wrist_position[2]
            self._sum_z_err += abs(lz - rz)
            self._n_z += 1
            
        # --------- collision counting (every step) -------------------
        if self._track_collisions and self._robot is not None and (self._frame % self._slip_window == 0):
            current_scene_contact: Set[int] = set()
            current_robot_contact: Set[Tuple[int,int]] = set()

            contacts = self._mojo.physics.data.contact
            external_env = self._scene_geoms - self._ignore_geoms # define the external environment
            for c in contacts:
                if c.dist > _DEFAULT_COLLISION_MARGIN:
                    continue
                g1, g2 = int(c.geom1), int(c.geom2)
                o1, o2 = self._geom_owner(g1), self._geom_owner(g2)
                
                if o1 == o2 == "robot":   
                    pair = tuple(sorted((g1, g2)))          # unique unordered pair
                    current_robot_contact.add(pair)          # add to current robot contact
                    continue                                # nothing else to check

                elif {"robot", "scene"} == {o1, o2}:
                    scene_gid = g1 if o1 == "scene" else g2
                    if scene_gid in external_env:
                        # add to current scene 
                        current_scene_contact.add(scene_gid)
                    continue                   
            # consider the robot geom collisions as a set of pairs     
            new_robot_contacts = current_robot_contact - self._past_robot_contacts
            self._self_collision_cnt += len(new_robot_contacts)
            self._past_robot_contacts = current_robot_contact
                        
            # update the set of active scene contacts
            new_contacts = current_scene_contact - self._past_scene_contacts
            self._env_collision_cnt += len(new_contacts)
            self._past_scene_contacts = current_scene_contact

        # slip detection every N frames
        if self._track_slip and (self._frame % self._slip_window == 0):
            # print(f"slip detection: {self._frame}")
            for obj_idx, obj in enumerate(self._slip_objs):
                key = f"object_{obj_idx + 1}"
                for side, grip in self.robot.grippers.items():
                    idx = (obj, side)
                    prev_hold, prev_qpos = self._prev_state[idx]
                    cur_hold, cur_qpos = grip.is_holding_object(obj), grip.qpos

                    if prev_hold and not cur_hold and (cur_qpos <= prev_qpos):
                        self._metrics_slip_count += 1
                        self._slip_count_per_object[key] += 1

                    self._prev_state[idx] = (cur_hold, cur_qpos)

        self._frame += 1
        # print(f'frame_count: {self._frame}')


    # ───────────────────────── FINALISE ────────────────────────────
    def _metric_finalize(
        self,
        success_flag: bool,
        target_distance: Optional[Union[float, Dict[Any, float]]] = None,
        pose_error:    Optional[Union[float, Dict[Any, float]]] = None,
    ):
        m = self._metrics
        m["completion_time"] = time.time() - self.start_time

        # slip results collected during _metric_step
        m["slip_count"]             = self._metrics_slip_count
        m["slip_count_per_object"]  = self._slip_count_per_object
        
        # -------- collisions ----
        if self._track_collisions:
            m["env_collision_count"]  = self._env_collision_cnt
            m["self_collision_count"] = self._self_collision_cnt
        # -------- task stages ---   (True / False flags)
        if self._stage_flags:
            m["task_stage_reached"] = dict(self._stage_flags)


        # -------- store distance(s) --------------------------------
        if target_distance is not None:
            if isinstance(target_distance, dict):
                m["target_distance"] = {
                    k: float(v) for k, v in target_distance.items()
                }
            else:                              # single number
                m["target_distance"] = float(target_distance)

        # -------- store pose‑error(s) ------------------------------
        if pose_error is not None:
            if isinstance(pose_error, dict):
                m["object_pose_error"] = {
                    k: float(v) for k, v in pose_error.items()
                }
            else:
                m["object_pose_error"] = float(pose_error)

        m["success"] = float(success_flag)

        # velocity‑sync score   (lower avg error ⇒ higher score)
        if self._track_vel and self._n_vel and self.robot._multiarm:
            avg_err = self._sum_vel_err / self._n_vel
            m["bimanual_arm_velocity_difference"] = float(avg_err)

        # vertical‑sync score
        if self._track_vert and self._n_z and self.robot._multiarm:
            avg_z = self._sum_z_err / self._n_z
            m["bimanual_gripper_vertical_difference"] = float(avg_z)

        return dict(m)

    # ─────────────────────── collision helpers ───────────────────────
    def _cache_geoms(self) -> None:
        """Build three sets: robot geoms, scene geoms, ignored (slip) geoms."""
        self._robot_geoms:  Set[int] = set()
        self._scene_geoms:  Set[int] = set()
        self._ignore_geoms: Set[int] = set()

        # all robot bodies (pelvis + every arm)
        def collect(body: Body):
            for g in body.geoms:
                gid = int(self._mojo.physics.bind(g.mjcf).element_id)
                self._robot_geoms.add(gid)

        collect(self._robot.pelvis)
        for arm in self._robot._arms.values():
            collect(arm.body)

        # slip-object geoms we want to ignore in env collision count
        for obj in self._slip_objs:
            for g in get_colliders(obj):
                gid = int(self._mojo.physics.bind(g.mjcf).element_id)
                self._ignore_geoms.add(gid)

        # everything not robot gets added to scene geoms
        for gid in range(self._mojo.physics.model.ngeom):
            if gid not in self._robot_geoms:
                self._scene_geoms.add(gid)
                
        # print(f"robot geoms: {self._robot_geoms}")
        # print(f"scene geoms: {self._scene_geoms}")
        # print(f"target geoms: {self._ignore_geoms}")

    def _geom_owner(self, geom_id: int) -> str:
        if geom_id in self._robot_geoms:
            return "robot"
        if geom_id in self._scene_geoms:
            return "scene"
        return "other"
    
    def _metric_stage(self, stage_idx: int, success: Optional[bool] = None):
        """
        Call this from the *environment* whenever a new sub-goal is achieved.
        e.g  self._metric_stage(1) after the first mug is grasped.
        """
        self._stage_flags[stage_idx] = success if success is not None else True
        
    def get_metric_stage(self, stage_idx: int=1) -> bool:
        """Get the stage status  for each progression"""
        return bool(self._stage_flags.get(stage_idx, False))
    
    @staticmethod
    def _arm_speed_norm(arm_qvel) -> float:
        """Scalar joint‑space speed (L2‑norm of qvel)."""
        return float(np.linalg.norm(arm_qvel, ord=2))
    
    @staticmethod
    def _obj_key(obj):
        """Return a stable dict key for an object."""
        return getattr(obj, "name", str(id(obj)))