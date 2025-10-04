# scara_5bar_refactor.py
# ------------------------------------------------------------
# PyBullet SCARA 5-Bar Simulator (refactored for readability)
# ------------------------------------------------------------
from __future__ import annotations
import math
import time
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import pybullet as p
import pybullet_data

# =========================
# Config & Kinematic Params
# =========================

@dataclass(frozen=True)
class FiveBarParams:
    l0: float = 0.0415    # half base offset from center to shoulder
    l1: float = 0.25664   # proximal link length
    l2: float = 0.26256   # distal link length

# Named links/joints expected in the URDF
LINK_NAMES = {
    "base": "base_link",
    "prox_r": "proxima_r_link",
    "prox_l": "proxima_l_link",
    "dist_r": "distal_r_link",
    "dist_l": "distal_l_link",
    "ee_r": "end_effector_right",
    "ee_l": "end_effector_left",
}
JOINT_NAMES = {
    "z": "base_joint",
    "a1": "proxima_l_joint",
    "a2": "proxima_r_joint",
}

CAMERA_CONFIG = dict(distance=5.0, yaw=0.0, pitch=-89, target=[0.0, 0.0, 0.0])
GRAVITY = (0, 0, -9.81)
SIM_DT = 1.0 / 240.0
TEXT_LIFETIME = 0.5

# ===========
# Math Utils
# ===========

def five_bar_fk(theta_a1: float, theta_a2: float, pms: FiveBarParams) -> Optional[Tuple[float, float]]:
    """
    Forward kinematics for 5-bar planar end-effector (x,y).
    Returns None if geometry invalid (e.g., beyond closure).
    """
    m = 2 * pms.l0 + pms.l1 * (math.cos(theta_a2) - math.cos(theta_a1))
    n = pms.l1 * (math.sin(theta_a2) - math.sin(theta_a1))
    d = math.hypot(m, n)
    if d >= (2 * pms.l2):            # not closable
        return None

    phi1 = math.acos(d / (2 * pms.l2))
    phi2 = math.atan2(n, m)
    theta_p1 = phi1 + phi2

    x = -pms.l0 + pms.l1 * math.cos(theta_a1) + pms.l2 * math.cos(theta_p1)
    y =        0 + pms.l1 * math.sin(theta_a1) + pms.l2 * math.sin(theta_p1)
    return (x, y)

def five_bar_ik(x: float, y: float, pms: FiveBarParams) -> Optional[Tuple[float, float]]:
    """
    Inverse kinematics → (shoulder1, shoulder2) for left(right) actuated angles.
    Returns None if unreachable.
    """
    beta1 = math.atan2(y, (pms.l0 + x))      # left shoulder bearing
    beta2 = math.atan2(y, (pms.l0 - x))      # right shoulder bearing

    r1 = math.hypot((pms.l0 + x), y)
    r2 = math.hypot((pms.l0 - x), y)

    # Law of cosines for elbow angles
    c1 = (pms.l1**2 + r1**2 - pms.l2**2) / (2 * pms.l1 * r1)
    c2 = (pms.l1**2 + r2**2 - pms.l2**2) / (2 * pms.l1 * r2)

    if abs(c1) > 1.0 or abs(c2) > 1.0:
        return None

    alpha1 = math.acos(c1)
    alpha2 = math.acos(c2)

    shoulder1 = beta1 + alpha1
    shoulder2 = math.pi - beta2 - alpha2
    return (shoulder1, shoulder2)

# ===========================
# Simulator Wrapper / Driver
# ===========================

class Scara5BarSim:
    def __init__(self, urdf_path: str = "urdf/scara.urdf", params: FiveBarParams = FiveBarParams()):
        self.params = params
        self.client = p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(*GRAVITY)

        p.loadURDF("plane.urdf")
        p.resetDebugVisualizerCamera(CAMERA_CONFIG["distance"],
                                     CAMERA_CONFIG["yaw"],
                                     CAMERA_CONFIG["pitch"],
                                     CAMERA_CONFIG["target"])

        self.robot = p.loadURDF(urdf_path, basePosition=[0, 0, 0])
        self.joint_index: Dict[str, int] = self._map_joints(JOINT_NAMES)
        self.link_index: Dict[str, int] = self._map_links(LINK_NAMES)

        # Closed-loop constraint between both EE stubs (point2point)
        p.createConstraint(
            parentBodyUniqueId=self.robot,
            parentLinkIndex=self.link_index["ee_r"],
            childBodyUniqueId=self.robot,
            childLinkIndex=self.link_index["ee_l"],
            jointType=p.JOINT_POINT2POINT,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0.0, 0.0, 0.0],
            childFramePosition=[0.0, 0.0, 0.0],
        )

        # GUI sliders
        self.ui = self._create_ui()

    # ---- discovery helpers
    def _map_joints(self, wanted: Dict[str, str]) -> Dict[str, int]:
        idx: Dict[str, int] = {}
        for i in range(p.getNumJoints(self.robot)):
            jinfo = p.getJointInfo(self.robot, i)
            name = jinfo[1].decode("utf-8")
            for key, want in wanted.items():
                if name == want:
                    idx[key] = i
        missing = [k for k in wanted if k not in idx]
        if missing:
            raise RuntimeError(f"Missing joint(s) in URDF: {missing}")
        return idx

    def _map_links(self, wanted: Dict[str, str]) -> Dict[str, int]:
        idx: Dict[str, int] = {}
        for i in range(p.getNumJoints(self.robot)):
            jinfo = p.getJointInfo(self.robot, i)
            lname = jinfo[12].decode("utf-8")
            for key, want in wanted.items():
                if lname == want:
                    idx[key] = i
        # base_link is not a “joint”; getLinkState accepts -1 for base if needed.
        if "base" not in idx:
            # try to find base_link by scanning again (some URDFs expose it differently)
            pass
        missing = [k for k in wanted if k not in idx and k != "base"]
        if missing:
            raise RuntimeError(f"Missing link(s) in URDF: {missing}")
        return idx

    # ---- UI
    def _create_ui(self) -> Dict[str, int]:
        ui = {
            # correct order: (name, min, max, start)
            "reset":      p.addUserDebugParameter("reset", 0, 1, 1),
            "mode":       p.addUserDebugParameter("mode (0=auto,1=manual)", 0, 1, 1),
            "a1_deg":     p.addUserDebugParameter("Joint 1 (deg)", -180, 180, 135),
            "a2_deg":     p.addUserDebugParameter("Joint 2 (deg)", -180, 180, 45),
            "z_m":          p.addUserDebugParameter("Joint 3 (m)", 0.0, 0.8, 0.0),
            # for auto mode (target x,y)
            "x":          p.addUserDebugParameter("EE X (m)", -0.4, 0.4, 0.0),
            "y":          p.addUserDebugParameter("EE Y (m)", -0.0, 0.6, (math.sqrt(2)/2)*(self.params.l1 + self.params.l2)*0.0),
            "z":          p.addUserDebugParameter("EE Z (m)", 0.0, 0.8, 0.0),
        }
        return ui

    # ---- run loop
    def run(self) -> None:
        prev_print = 0.0
        default_angles = (math.radians(135.0), math.radians(45.0))

        try:
            while True:
                p.stepSimulation()

                mode_val = int(round(p.readUserDebugParameter(self.ui["mode"])))
                mode = "manual" if mode_val == 1 else "auto"

                # read joints
                jp = {
                    name: p.getJointState(self.robot, jidx)[0]
                    for name, jidx in self.joint_index.items()
                }

                # FK (for display)
                fk_xy = five_bar_fk(jp["a1"], jp["a2"], self.params)
                z = jp["z"]

                # target setpoint
                if mode == "manual":
                    tgt_a1 = math.radians(p.readUserDebugParameter(self.ui["a1_deg"]))
                    tgt_a2 = math.radians(p.readUserDebugParameter(self.ui["a2_deg"]))
                    joint_z = p.readUserDebugParameter(self.ui["z_m"])
                    tgt_z  = joint_z   # manual: pakai input langsung dari joint slider

                else:
                    tx = p.readUserDebugParameter(self.ui["x"])
                    ty = p.readUserDebugParameter(self.ui["y"])
                    ik = five_bar_ik(tx, ty, self.params)
                    if ik is None:
                        # keep previous or fall back to default if IK fails
                        tgt_a1, tgt_a2 = jp["a1"], jp["a2"]
                    else:
                        tgt_a1, tgt_a2 = ik
                    tgt_z = p.readUserDebugParameter(self.ui["z"])

                # reset logic
                if int(round(p.readUserDebugParameter(self.ui["reset"]))) == 0:
                    tgt_a1, tgt_a2 = default_angles
                    p.removeAllUserParameters()
                    self.ui = self._create_ui()

                # drive motors
                p.setJointMotorControlArray(
                    bodyUniqueId=self.robot,
                    jointIndices=[self.joint_index["z"], self.joint_index["a1"], self.joint_index["a2"]],
                    controlMode=p.POSITION_CONTROL,
                    targetPositions=[tgt_z, tgt_a1, tgt_a2],
                )

                # annotate every ~0.5 s
                now = time.time()
                if now - prev_print > 0.5:
                    if fk_xy is not None:
                        xe, ye = fk_xy
                        p.addUserDebugText(f"ee_x: {xe:0.3f}", [1.25, -1.3, 2.0], [1, 0, 0], lifeTime=TEXT_LIFETIME)
                        p.addUserDebugText(f"ee_y: {ye:0.3f}", [1.25, -1.6, 1.5], [1, 0, 0], lifeTime=TEXT_LIFETIME)
                        p.addUserDebugText(f"ee_z: {z:0.3f}",  [1.25, -1.9, 1.0], [1, 0, 0], lifeTime=TEXT_LIFETIME)

                        if mode == "auto":
                            p.addUserDebugText(f"target_x: {xe:0.3f}", [-1.25, -1.3, 0], [1, 0, 0], lifeTime=TEXT_LIFETIME)
                            p.addUserDebugText(f"target_y: {ye:0.3f}", [-1.25, -1.6, 0], [1, 0, 0], lifeTime=TEXT_LIFETIME)
                            p.addUserDebugText(f"target_z: {z:0.3f}",  [-1.25, -1.9, 0], [1, 0, 0], lifeTime=TEXT_LIFETIME)
                    else:
                        p.addUserDebugText("FK: unreachable/invalid", [0, 0, 1], [1, 0, 0], lifeTime=TEXT_LIFETIME)
                    prev_print = now

                time.sleep(SIM_DT)
        except KeyboardInterrupt:
            pass
        finally:
            p.disconnect()

# =========
# Entrypoint
# =========

if __name__ == "__main__":
    sim = Scara5BarSim(urdf_path="urdf/scara.urdf", params=FiveBarParams())
    sim.run()