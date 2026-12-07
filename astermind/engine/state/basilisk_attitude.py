"""Basilisk adapter. Matrices map body coordinates into the reference frame."""

import numpy as np
from Basilisk.simulation import spacecraft
from Basilisk.utilities import RigidBodyKinematics as rbk
from Basilisk.utilities import SimulationBaseClass, macros


def propagate(attitude, count, step_s):
    initial = rbk.euler3212C(np.radians(attitude.yaw_pitch_roll_deg))
    if attitude.mode == "nadir":
        return [initial.T]
    sim = SimulationBaseClass.SimBaseClass()
    process = sim.CreateNewProcess("dynamics")
    step_ns = macros.sec2nano(step_s)
    process.addTask(sim.CreateNewTask("propagate", step_ns))
    craft = spacecraft.Spacecraft()
    craft.ModelTag = "rigidBody"
    craft.hub.mHub = 1.
    craft.hub.IHubPntBc_B = np.diag(attitude.principal_inertia_kg_m2).tolist()
    craft.hub.sigma_BNInit = rbk.C2MRP(initial).tolist()
    craft.hub.omega_BN_BInit = np.radians(attitude.omega_body_deg_s).tolist()
    sim.AddModelToTask("propagate", craft)
    history = craft.scStateOutMsg.recorder()
    sim.AddModelToTask("propagate", history)
    sim.InitializeSimulation()
    sim.ConfigureStopTime((count - 1) * step_ns)
    sim.ExecuteSimulation()
    if len(history.times()) != count:
        raise ValueError("incomplete Basilisk attitude history")
    return [rbk.MRP2C(sigma).T for sigma in history.sigma_BN]
