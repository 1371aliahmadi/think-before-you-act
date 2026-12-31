"""LIBERO as a small, exact simulator: reset to a chosen start, step, save the state, restore it.

Uses LIBERO (MIT licence) and robosuite (MIT licence).
"""
import contextlib
import copy
import io
import os

import numpy as np
import torch

DUMMY = np.array([0, 0, 0, 0, 0, 0, -1.0])  # arm stays, gripper open
MAX_STEPS = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
# robosuite reads every sensor on its own clock; without these a restored run reads other sub-steps
CLOCK = ("_time_since_last_sample", "_current_delay", "_current_observed_value", "_sampled")
SETTLE_STEPS = 10  # objects start slightly in the air, as in LeRobot


def quat_to_axisangle(q):
    """Quaternion (x, y, z, w) to rotation axis times angle."""
    w = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(max(1.0 - w * w, 0.0))
    return np.zeros(3) if den < 1e-10 else q[:3] * 2.0 * np.arccos(w) / den


class LiberoSim:
    def __init__(self, suite: str, task_id: int, size: int = 256):
        with contextlib.redirect_stdout(io.StringIO()):
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv

            task_suite = benchmark.get_benchmark_dict()[suite]()
        task = task_suite.get_task(task_id)
        self.suite, self.task_id, self.language = suite, task_id, task.language
        self.max_steps = MAX_STEPS[suite]
        init_file = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
        self.init_states = np.asarray(torch.load(init_file, weights_only=False))
        with contextlib.redirect_stdout(io.StringIO()):
            self.env = OffScreenRenderEnv(
                bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                camera_heights=size, camera_widths=size, control_freq=20)
        self.env.seed(0)
        self.env.reset()
        loose = self.env.env.objects_dict  # objects that can move freely, not cabinets or stoves
        self.target = next((o for o in self.env.obj_of_interest if o in loose), None)  # the object that must be moved
        self.t, self.velocity, self.carried = 0, None, False

    # ---------------------------------------------------------------- reset and step
    def reset(self, init_id: int, offset=(0.0, 0.0)):
        """Start position number `init_id`; the target object is moved by `offset` metres on the table."""
        self.env.reset()
        self.env.set_init_state(self.init_states[init_id])
        if np.any(np.asarray(offset) != 0) and self.target:
            adr = self._target_qpos()
            self.env.sim.data.qpos[adr:adr + 2] += np.asarray(offset)
            self.env.sim.forward()
        for _ in range(SETTLE_STEPS):
            raw = self.env.step(DUMMY)[0]
        self.t = 0
        self.velocity, self.carried = None, False
        return self._obs(raw)

    # ---------------------------------------------------------------- a target object that moves (step 7)
    def set_motion(self, speed, angle, reach=0.05):
        """The target slides back and forth on the table: `speed` in m/s, `reach` metres to each side of its start."""
        adr = self._target_qpos()
        self.velocity = None if speed == 0 else speed * np.array([np.cos(angle), np.sin(angle)])
        self.origin, self.reach = np.array(self.env.sim.data.qpos[adr:adr + 3]), reach

    def _slide(self):
        """One 50 ms slide. Pauses while the gripper touches the object, ends for good once it was lifted by 2 cm."""
        adr, q, env = self._target_qpos(), self.env.sim.data.qpos, self.env.env
        self.carried |= q[adr + 2] - self.origin[2] > 0.02
        if self.carried or env.check_contact(env.robots[0].gripper, env.objects_dict[self.target]):
            return
        way = float((q[adr:adr + 2] - self.origin[:2]) @ self.velocity) / np.linalg.norm(self.velocity)
        if way > self.reach:  # turn around at both ends
            self.velocity = -self.velocity
        q[adr:adr + 2] += self.velocity * 0.05

    def start_problem(self, init_id, offset):
        """Is this start physically fine? Returns "" or the reason: the object fell, tipped, or pushed something."""
        poses = {}
        for off in ((0.0, 0.0), offset):
            self.reset(init_id, off)
            if self.env.check_success():
                return "already solved"
            d, names = self.env.sim.data, list(self.env.env.objects_dict)
            poses[off] = {n: (d.get_body_xpos(self.env.env.objects_dict[n].root_body).copy(),
                              d.get_body_xmat(self.env.env.objects_dict[n].root_body)[2, 2]) for n in names}
        still, moved = poses[(0.0, 0.0)], poses[offset]
        for n in still:
            want = still[n][0] + (np.array([*offset, 0.0]) if n == self.target else 0.0)
            if np.abs(moved[n][0] - want).max() > 0.01:
                return f"{n} moved by itself"
            if abs(moved[n][1] - still[n][1]) > 0.02:
                return f"{n} tipped"
        return ""

    def path_problem(self, init_id, offset, angle, speed=0.04):
        """Can the target slide once back and forth while the arm waits, without tipping or pushing something?"""
        self.reset(init_id, offset)
        env, d = self.env.env, self.env.sim.data
        body = lambda n: env.objects_dict[n].root_body
        pos = {n: d.get_body_xpos(body(n)).copy() for n in env.objects_dict}
        up = d.get_body_xmat(body(self.target))[2, 2]
        self.set_motion(speed, angle)
        for _ in range(int(4 * self.reach / speed / 0.05) + 1):
            self.step(DUMMY)
        for n in pos:
            shift = np.abs(d.get_body_xpos(body(n)) - pos[n])
            if n != self.target and shift.max() > 0.01:
                return f"pushed {n}"
        if self.carried or abs(d.get_body_xmat(body(self.target))[2, 2] - up) > 0.02:
            return "target tipped or was lifted"
        return ""

    def step(self, action):
        """One 50 ms step. Returns (observation, success)."""
        if self.velocity is not None:
            self._slide()
        raw = self.env.step(np.asarray(action, dtype=np.float64))[0]
        self.t += 1
        return self._obs(raw), bool(self.env.check_success())

    # ---------------------------------------------------------------- save and restore
    def save(self):
        """Everything the next step depends on: physics, warm start, controller goal, gripper, sensor clocks."""
        d, robot = self.env.sim.data, self.env.robots[0]
        c = robot.controller
        return dict(state=self.env.sim.get_state().flatten().copy(), warm=np.array(d.qacc_warmstart),
                    ctrl=np.array(d.ctrl), t=self.t, grip=np.array(robot.gripper.current_action),
                    goal_pos=None if c.goal_pos is None else np.array(c.goal_pos),
                    goal_ori=None if c.goal_ori is None else np.array(c.goal_ori),
                    clocks={k: {a: copy.deepcopy(getattr(o, a)) for a in CLOCK}
                            for k, o in self.env.env._observables.items()})

    def restore(self, s):
        env, robot = self.env.env, self.env.robots[0]
        env.timestep, env.done = 0, False
        self.env.sim.set_state_from_flattened(s["state"])
        d = self.env.sim.data
        d.ctrl[:] = s["ctrl"]
        self.env.sim.forward()
        robot.controller.update(force=True)
        robot.controller.goal_pos = None if s["goal_pos"] is None else s["goal_pos"].copy()
        robot.controller.goal_ori = None if s["goal_ori"] is None else s["goal_ori"].copy()
        robot.gripper.current_action = s["grip"].copy()
        d.qacc_warmstart[:] = s["warm"]
        self.t = s["t"]
        for name, values in s["clocks"].items():
            for a, v in values.items():
                setattr(self.env.env._observables[name], a, copy.deepcopy(v))
        return self._obs(self.env.env._get_observations())

    # ---------------------------------------------------------------- helpers
    def _target_qpos(self):
        return self.env.sim.model.get_joint_qpos_addr(self.env.env.objects_dict[self.target].joints[0])[0]

    def _obs(self, raw):
        """Two images (turned by 180 degrees, as SmolVLA saw them in training) and the 8 robot numbers."""
        state = np.concatenate([raw["robot0_eef_pos"], quat_to_axisangle(raw["robot0_eef_quat"]),
                                raw["robot0_gripper_qpos"]]).astype(np.float32)
        return dict(image=raw["agentview_image"][::-1, ::-1].copy(),
                    wrist=raw["robot0_eye_in_hand_image"][::-1, ::-1].copy(), state=state)

    def close(self):
        self.env.close()
