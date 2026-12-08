import mujoco
import mujoco.viewer
import numpy as np
import time

# Cartesian impedance control gains. These are multiplied by the task-space inertia
# matrix, so they act like acceleration gains: the closed-loop natural frequency is
# sqrt(gain) rad/s.
impedance_pos = np.asarray([200.0, 200.0, 200.0])  # [N/m]
impedance_ori = np.asarray([200.0, 200.0, 200.0])  # [Nm/rad]

# Joint impedance control gains for the nullspace task. These are joint torques per
# radian, so the wrist gains are kept low to respect the Panda's 12 Nm wrist limits.
Kp_null = np.asarray([50.0, 50.0, 50.0, 50.0, 10.0, 10.0, 10.0])

# Damping ratio for both Cartesian and joint impedance control.
damping_ratio = 1.0

# Gains for the twist computation. These should be between 0 and 1. 0 means no
# movement, 1 means move the end-effector to the target in one integration step.
Kpos: float = 0.95

# Gain for the orientation component of the twist computation. This should be
# between 0 and 1. 0 means no movement, 1 means move the end-effector to the target
# orientation in one integration step.
Kori: float = 0.95

# Integration timestep in seconds.
integration_dt: float = 1.0

# Maximum position [m] and orientation [rad] error fed to the controller. Clamping the
# error keeps a far-away target from commanding violent motions, which effectively caps
# the end-effector speed at roughly 0.5 * sqrt(impedance) * max_error (about 0.53 m/s
# and 1.4 rad/s with the gains above), keeping the joints within the Panda's velocity
# limits.
max_pos_error: float = 0.075
max_ori_error: float = 0.2

# Whether to enable gravity compensation.
gravity_compensation: bool = True

# Simulation timestep in seconds.
dt: float = 0.002


def main() -> None:
    assert mujoco.__version__ >= "3.1.0", "Please upgrade to mujoco 3.1.0 or later."

    # Load the model and data.
    model = mujoco.MjModel.from_xml_path("franka_emika_panda/scene.xml")
    data = mujoco.MjData(model)

    model.opt.timestep = dt

    # Compute damping and stiffness matrices.
    damping_pos = damping_ratio * 2 * np.sqrt(impedance_pos)
    damping_ori = damping_ratio * 2 * np.sqrt(impedance_ori)
    Kp = np.concatenate([impedance_pos, impedance_ori], axis=0)
    Kd = np.concatenate([damping_pos, damping_ori], axis=0)
    Kd_null = damping_ratio * 2 * np.sqrt(Kp_null)

    # End-effector site we wish to control.
    site_name = "attachment_site"
    site_id = model.site(site_name).id

    # Get the dof and torque actuator ids for the arm joints we wish to control. These
    # are copied from the XML file. The Panda also has two finger joints driven by a
    # single gripper actuator, which is not part of the operational space controller.
    joint_names = [
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
    ]
    actuator_names = [
        "torque1",
        "torque2",
        "torque3",
        "torque4",
        "torque5",
        "torque6",
        "torque7",
    ]
    joint_ids = np.array([model.joint(name).id for name in joint_names])
    dof_ids = model.jnt_dofadr[joint_ids]
    qpos_ids = model.jnt_qposadr[joint_ids]
    actuator_ids = np.array([model.actuator(name).id for name in actuator_names])

    # The Panda model has two sets of arm actuators: position actuators (group 0,
    # enabled by default) and joint torque actuators (group 1, disabled by default).
    # Operational space control commands joint torques, so disable group 0 and enable
    # group 1. The gripper actuator (group 2) stays enabled.
    model.opt.disableactuator = 1 << 0

    # Initial joint configuration saved as a keyframe in the XML file. The keyframe
    # also sets the gripper actuator, which keeps the hand open.
    key_name = "home"
    key_id = model.key(key_name).id
    q0 = model.key(key_name).qpos[qpos_ids]

    # Mocap body we will control with our mouse.
    mocap_name = "target"
    mocap_id = model.body(mocap_name).mocapid[0]

    # Pre-allocate numpy arrays.
    jac = np.zeros((6, model.nv))
    twist = np.zeros(6)
    site_quat = np.zeros(4)
    site_quat_conj = np.zeros(4)
    error_quat = np.zeros(4)
    M_inv = np.zeros((model.nv, model.nv))
    Mx = np.zeros((6, 6))
    eye = np.eye(len(dof_ids))

    with mujoco.viewer.launch_passive(
        model=model,
        data=data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        # Reset the simulation.
        mujoco.mj_resetDataKeyframe(model, data, key_id)

        # Reset the free camera.
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)

        # Enable site frame visualization.
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
        while viewer.is_running():
            step_start = time.time()

            # Spatial velocity (aka twist).
            dx = data.mocap_pos[mocap_id] - data.site(site_id).xpos
            twist[:3] = Kpos * dx / integration_dt
            mujoco.mju_mat2Quat(site_quat, data.site(site_id).xmat)
            mujoco.mju_negQuat(site_quat_conj, site_quat)
            mujoco.mju_mulQuat(error_quat, data.mocap_quat[mocap_id], site_quat_conj)
            mujoco.mju_quat2Vel(twist[3:], error_quat, 1.0)
            twist[3:] *= Kori / integration_dt

            # Clamp the position and orientation errors.
            pos_norm = np.linalg.norm(twist[:3])
            if pos_norm > max_pos_error:
                twist[:3] *= max_pos_error / pos_norm
            ori_norm = np.linalg.norm(twist[3:])
            if ori_norm > max_ori_error:
                twist[3:] *= max_ori_error / ori_norm

            # Jacobian, restricted to the arm joints. The finger joints do not move
            # the attachment site, so their columns are zero anyway.
            mujoco.mj_jacSite(model, data, jac[:3], jac[3:], site_id)
            J = jac[:, dof_ids]

            # Compute the task-space inertia matrix. Since the finger columns of the
            # Jacobian are zero, only the arm block of the inverse mass matrix matters.
            mujoco.mj_solveM(model, data, M_inv, np.eye(model.nv))
            M_inv_arm = M_inv[np.ix_(dof_ids, dof_ids)]
            Mx_inv = J @ M_inv_arm @ J.T
            if abs(np.linalg.det(Mx_inv)) >= 1e-2:
                Mx = np.linalg.inv(Mx_inv)
            else:
                Mx = np.linalg.pinv(Mx_inv, rcond=1e-2)

            # Compute generalized forces.
            dq = data.qvel[dof_ids]
            tau = J.T @ Mx @ (Kp * twist - Kd * (J @ dq))

            # Add joint task in nullspace.
            Jbar = M_inv_arm @ J.T @ Mx
            ddq = Kp_null * (q0 - data.qpos[qpos_ids]) - Kd_null * dq
            tau += (eye - J.T @ Jbar.T) @ ddq

            # Add gravity compensation.
            if gravity_compensation:
                tau += data.qfrc_bias[dof_ids]

            # Set the control signal and step the simulation.
            np.clip(tau, *model.actuator_ctrlrange[actuator_ids].T, out=tau)
            data.ctrl[actuator_ids] = tau
            mujoco.mj_step(model, data)

            viewer.sync()
            time_until_next_step = dt - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


if __name__ == "__main__":
    main()
