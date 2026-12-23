"""Stage 1 prep: ALOHA sim (gym-aloha assets) without the gym wrapper. Run with .venv311, MUJOCO_GL=egl.

Scripted demonstrations follow ACT's recipe: run a waypoint policy in the end-effector (mocap) env,
record the joint trajectory, replay it as 14-D absolute joint targets in the joint-control env.
Added here: a discrete mode variable with known probabilities (so the behaviour distribution is
known), waypoint noise, state-only stepping (no rendering), and oracle object state.

Transfer Cube modes (handover place): 0 = near (y 0.44), 1 = far (y 0.56); P(mode 1) = P_FAR.
"""
import collections
import numpy as np
from dm_control import mujoco
from mujoco import __version__ as mujoco_version
from dm_control.rl import control
from gym_aloha.constants import ASSETS_DIR, DT
from gym_aloha.tasks import sim as sim_tasks
from gym_aloha.tasks import sim_end_effector as ee_tasks

T_EP, P_FAR = 400, 0.7


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def qaxis(axis, deg):
    h = np.deg2rad(deg) / 2
    return np.concatenate([[np.cos(h)], np.sin(h) * np.asarray(axis, float)])


def _state_obs(task_cls):
    """Subclass a gym-aloha task so observations skip rendering unless `render` is set."""
    class Fast(task_cls):
        render = False
        def get_observation(self, physics):
            obs = collections.OrderedDict(qpos=self.get_qpos(physics), qvel=self.get_qvel(physics),
                                          env_state=self.get_env_state(physics))
            if self.render:
                obs["images"] = {"top": physics.render(height=480, width=640, camera_id="top")}
            if hasattr(physics.data, "mocap_pos") and physics.data.mocap_pos.shape[0] >= 2:
                obs["mocap_pose_left"] = np.concatenate([physics.data.mocap_pos[0], physics.data.mocap_quat[0]])
                obs["mocap_pose_right"] = np.concatenate([physics.data.mocap_pos[1], physics.data.mocap_quat[1]])
            obs["gripper_ctrl"] = physics.data.ctrl.copy()
            return obs
    return Fast


def make_env(task="transfer_cube", ee=False, render=False):
    name = {("transfer_cube", False): ("bimanual_viperx_transfer_cube.xml", sim_tasks.TransferCubeTask),
            ("transfer_cube", True): ("bimanual_viperx_end_effector_transfer_cube.xml", ee_tasks.TransferCubeEndEffectorTask),
            ("insertion", False): ("bimanual_viperx_insertion.xml", sim_tasks.InsertionTask),
            ("insertion", True): ("bimanual_viperx_end_effector_insertion.xml", ee_tasks.InsertionEndEffectorTask)}[(task, ee)]
    physics = mujoco.Physics.from_xml_path(str(ASSETS_DIR / name[0]))
    if ee:
        # Under MuJoCo 3 the stock weld (solimp .25 .25) lets the gripper lag its mocap target by ~7 cm and
        # ACT's scripted grasps miss. Stiffen it; keep the weld offset MuJoCo computes at the zero pose.
        if int(mujoco_version.split(".")[0]) >= 3:
            physics.model.eq_solimp[:, 0], physics.model.eq_solimp[:, 1] = 0.9, 0.95
    t = _state_obs(name[1])()
    t.render = render
    return control.Environment(physics, t, float("inf"), control_timestep=DT, n_sub_steps=None, flat_observation=False)


def interp(traj, t):
    """ACT-style linear interpolation between waypoints (dicts with t, xyz, quat, gripper)."""
    i = max(k for k, w in enumerate(traj) if w["t"] <= t)
    if i == len(traj) - 1:
        w = traj[i]; return np.concatenate([w["xyz"], w["quat"], [w["gripper"]]])
    a, b = traj[i], traj[i + 1]
    f = (t - a["t"]) / (b["t"] - a["t"])
    return np.concatenate([a["xyz"] + (b["xyz"] - a["xyz"]) * f, a["quat"] + (b["quat"] - a["quat"]) * f,
                           [a["gripper"] + (b["gripper"] - a["gripper"]) * f]])


def transfer_cube_waypoints(obs, mode, rng, noise=0.005):
    """ACT PickAndTransferPolicy with the handover point chosen by `mode`."""
    L0, R0 = obs["mocap_pose_left"], obs["mocap_pose_right"]
    box = np.array(obs["env_state"])[:3]
    pick_q = qmul(R0[3:], qaxis([0, 1, 0], -60))
    meet_q = qaxis([1, 0, 0], 90)
    meet = np.array([0.0, 0.56 if mode else 0.44, 0.25]) + rng.normal(0, noise, 3)
    j = lambda: rng.normal(0, noise, 3)
    I = np.array([1.0, 0, 0, 0])
    left = [dict(t=0, xyz=L0[:3], quat=L0[3:], gripper=0),
            dict(t=100, xyz=meet + [-0.1, 0, -0.02] + j(), quat=meet_q, gripper=1),
            dict(t=260, xyz=meet + [0.02, 0, -0.02], quat=meet_q, gripper=1),
            dict(t=310, xyz=meet + [0.02, 0, -0.02], quat=meet_q, gripper=0),
            dict(t=360, xyz=meet + [-0.1, 0, -0.02], quat=I, gripper=0),
            dict(t=400, xyz=meet + [-0.1, 0, -0.02], quat=I, gripper=0)]
    right = [dict(t=0, xyz=R0[:3], quat=R0[3:], gripper=0),
             dict(t=90, xyz=box + [0, 0, 0.08] + j(), quat=pick_q, gripper=1),
             dict(t=130, xyz=box + [0, 0, -0.015], quat=pick_q, gripper=1),
             dict(t=170, xyz=box + [0, 0, -0.015], quat=pick_q, gripper=0),
             dict(t=200, xyz=meet + [0.05, 0, 0] + j(), quat=pick_q, gripper=0),
             dict(t=220, xyz=meet, quat=pick_q, gripper=0),
             dict(t=310, xyz=meet, quat=pick_q, gripper=0),
             dict(t=360, xyz=meet + [0.1, 0, 0], quat=pick_q, gripper=1),
             dict(t=400, xyz=meet + [0.1, 0, 0], quat=pick_q, gripper=1)]
    return left, right


def scripted_episode(seed, task="transfer_cube", mode=None, envs=None):
    """Returns dict(qpos [T+1,14], action [T,14], env_state [T+1,7], reward [T], mode, success)."""
    assert task == "transfer_cube", "insertion script not written yet"
    rng = np.random.RandomState(seed)
    mode = int(rng.rand() < P_FAR) if mode is None else mode
    ee, jt = envs or (make_env(task, True), make_env(task, False))
    ee.task.random.seed(seed)
    np.random.seed(seed)                       # gym-aloha samples the box pose from the global RNG
    ts = ee.reset()
    box0 = np.array(ts.observation["env_state"]).copy()
    left, right = transfer_cube_waypoints(ts.observation, mode, rng)
    joint_traj, grip = [], []
    for t in range(T_EP):
        a = np.concatenate([interp(left, t), interp(right, t)])
        ts = ee.step(a)
        q = ts.observation["qpos"].copy()
        c = ts.observation["gripper_ctrl"]
        from gym_aloha.constants import normalize_puppet_gripper_position as ng
        q[6], q[13] = ng(c[0]), ng(c[2])       # action gripper = commanded opening, as in ACT
        joint_traj.append(q)
    sim_tasks.BOX_POSE[0] = box0
    ts = jt.reset()
    Q, S, R = [ts.observation["qpos"].copy()], [np.array(ts.observation["env_state"]).copy()], []
    for a in joint_traj:
        ts = jt.step(a)
        Q.append(ts.observation["qpos"].copy()); S.append(np.array(ts.observation["env_state"]).copy()); R.append(ts.reward)
    return dict(qpos=np.array(Q, np.float32), action=np.array(joint_traj, np.float32), env_state=np.array(S, np.float32),
                reward=np.array(R, np.float32), mode=mode, success=bool(max(R) == jt.task.max_reward),      # ACT's criterion
                final_reward=float(R[-1]))
