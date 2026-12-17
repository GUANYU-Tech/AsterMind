"""Opt-in Basilisk feedback replay for finite-exposure photography.

All scipy rotations are active body-to-inertial rotations. The local inertial
axes coincide with along-track, cross-track and nadir at the initial epoch.
The commanded frame rotates uniformly. A limit violation invalidates the
entire proposed maneuver; an out-of-envelope torque is never credited.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .pointing import _dynamics_lock


@dataclass(frozen=True)
class Servo:
    inertia_kg_m2: tuple[float, float, float]
    mass_kg: float
    step_s: float
    k: float
    p: float
    torque_limit_nm: float
    max_rate_deg_s: float
    tolerance_deg: float
    rate_tolerance_deg_s: float
    settle_s: float

    def __post_init__(self):
        inertia = np.asarray(self.inertia_kg_m2)
        values = np.r_[inertia, self.mass_kg, self.step_s, self.k, self.p,
                       self.torque_limit_nm, self.max_rate_deg_s, self.tolerance_deg,
                       self.rate_tolerance_deg_s, self.settle_s]
        if (inertia.shape != (3,) or not np.isfinite(values).all() or
                np.min(values) <= 0 or 2 * max(inertia) > sum(inertia) or
                round(self.step_s * 1e9) < 1):
            raise ValueError("invalid closed-loop settings")


@dataclass(frozen=True)
class History:
    time: np.ndarray
    body: Rotation
    omega: np.ndarray
    torque: np.ndarray
    error_deg: np.ndarray
    rate_error_deg_s: np.ndarray
    servo: Servo

    def at(self, times):
        return Slerp(self.time, self.body)(times)

    def as_attitude(self, orbit_to_inertial):
        """Publish the measured body history to PointingModel for a local replay.

        Supply a rotation from the local orbital triad to the same inertial
        reference as the run at every sample. Replays start at time zero.
        """
        from astermind.builder.config.platform import Attitude

        if orbit_to_inertial.single or len(orbit_to_inertial) != len(self.time):
            raise ValueError("one orbit frame is required per feedback sample")
        quats = (orbit_to_inertial.inv() * self.body).as_quat()
        return Attitude(
            mode="sequence",
            principal_inertia_kg_m2=self.servo.inertia_kg_m2,
            samples=[dict(time_s=t, quaternion_xyzw=q) for t, q in zip(self.time, quats)],
        )

    def verify(self, start_s, end_s):
        """Check samples bracketing the entire settle and exposure interval."""
        if not (self.servo.settle_s <= start_s < end_s <= self.time[-1] + 1e-10):
            raise ValueError("incomplete settling or exposure interval")
        left = max(0, np.searchsorted(self.time, start_s - self.servo.settle_s, 'right') - 1)
        right = np.searchsorted(self.time, end_s, 'left') + 1
        span = slice(left, right)
        if np.max(np.linalg.norm(self.torque, axis=1)) > self.servo.torque_limit_nm:
            return "torque_limit"
        if np.rad2deg(np.max(np.linalg.norm(self.omega, axis=1))) > self.servo.max_rate_deg_s:
            return "slew_rate"
        if np.max(self.error_deg[span]) > self.servo.tolerance_deg:
            return "pointing_error"
        if np.max(self.rate_error_deg_s[span]) > self.servo.rate_tolerance_deg_s:
            return "unstable"
        return None


def replay(servo, initial, omega_body_rad_s, target, spin_inertial_rad_s, duration_s):
    """Run a rigid spacecraft with perfect navigation and a torque-limited acceptance test."""
    omega = np.asarray(omega_body_rad_s, dtype=float)
    spin = np.asarray(spin_inertial_rad_s, dtype=float)
    if (omega.shape != (3,) or spin.shape != (3,) or not initial.single or
            not target.single or duration_s <= 0 or
            not np.isfinite(np.r_[omega, spin, duration_s]).all()):
        raise ValueError("invalid feedback initial state")
    with _dynamics_lock:
        return _simulate(servo, initial, omega, target, spin, duration_s)


def _simulate(servo, initial, omega, target, spin, duration_s):
    from Basilisk.architecture import messaging
    from Basilisk.fswAlgorithms import attTrackingError, inertial3DSpin, mrpFeedback
    from Basilisk.simulation import extForceTorque, simpleNav, spacecraft
    from Basilisk.utilities import SimulationBaseClass

    simulation = SimulationBaseClass.SimBaseClass()
    process = simulation.CreateNewProcess("photo")
    step_ns = round(servo.step_s * 1e9)
    process.addTask(simulation.CreateNewTask("feedback", step_ns))
    craft = spacecraft.Spacecraft()
    inertia = np.diag(servo.inertia_kg_m2)
    craft.hub.mHub = float(servo.mass_kg)
    craft.hub.IHubPntBc_B = inertia.tolist()
    craft.hub.sigma_BNInit = initial.as_mrp().tolist()
    craft.hub.omega_BN_BInit = omega.tolist()
    actuator = extForceTorque.ExtForceTorque()
    craft.addDynamicEffector(actuator)
    nav = simpleNav.SimpleNav()
    nav.scStateInMsg.subscribeTo(craft.scStateOutMsg)
    command = messaging.AttRefMsgPayload()
    command.sigma_RN = target.as_mrp().tolist()
    reference = messaging.AttRefMsg().write(command)
    guidance = inertial3DSpin.inertial3DSpin()
    guidance.attRefInMsg.subscribeTo(reference)
    guidance.omega_RR0_R0 = target.inv().apply(spin).tolist()
    error = attTrackingError.attTrackingError()
    error.attNavInMsg.subscribeTo(nav.attOutMsg)
    error.attRefInMsg.subscribeTo(guidance.attRefOutMsg)
    controller = mrpFeedback.mrpFeedback()
    vehicle = messaging.VehicleConfigMsgPayload()
    vehicle.ISCPntB_B = inertia.ravel().tolist()
    properties = messaging.VehicleConfigMsg().write(vehicle)
    controller.vehConfigInMsg.subscribeTo(properties)
    controller.guidInMsg.subscribeTo(error.attGuidOutMsg)
    controller.K, controller.P = float(servo.k), float(servo.p)
    controller.Ki = -1.
    actuator.cmdTorqueInMsg.subscribeTo(controller.cmdTorqueOutMsg)
    states = craft.scStateOutMsg.recorder()
    torques = controller.cmdTorqueOutMsg.recorder()
    # Read the previous control command before integrating the next step.
    modules = (actuator, craft, nav, guidance, error, controller, states, torques)
    for i, module in enumerate(modules):
        module.ModelTag = f"feedback_{i}"
        simulation.AddModelToTask("feedback", module, ModelPriority=len(modules) - i)
    simulation.InitializeSimulation()
    count = int(np.ceil(duration_s * 1e9 / step_ns))
    simulation.ConfigureStopTime(count * step_ns)
    simulation.ExecuteSimulation()
    times = np.asarray(states.times(), dtype=float) / 1e9
    sigma = states.sigma_BN.copy()
    rates = states.omega_BN_B.copy()
    torque = torques.torqueRequestBody.copy()
    if (len(times) != count + 1 or len(torque) != len(times) or
            not np.isfinite(np.c_[times, sigma, rates, torque]).all()):
        raise RuntimeError("invalid Basilisk trajectory")
    body = Rotation.from_mrp(sigma)
    expected = Rotation.from_rotvec(times[:, None] * spin) * target
    pointing = np.rad2deg((expected.inv() * body).magnitude())
    residual = np.rad2deg(np.linalg.norm(body.apply(rates) - spin, axis=1))
    return History(times, body, rates, torque, pointing, residual, servo)
