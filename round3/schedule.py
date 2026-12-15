"""Online decisions only. This module has no data access or model dependencies."""
from dataclasses import dataclass

ARMS = ("Constant-1", "Constant-5", "Time-Guided", "Norm-Guided", "SGWD")
LIMIT = 16000
HALF = 2000
BOOST = 1.999


@dataclass(frozen=True)
class State:
    train_acc: float
    norm: float
    power: float


def at_update(t, arm, trigger):
    if arm == "Constant-5":
        return 5.
    if arm == "Constant-1" or trigger is None or trigger > LIMIT:
        return 1.
    offset = t-trigger
    if 1 <= offset <= HALF:
        return BOOST
    if HALF < offset <= 2*HALF:
        return 0.
    return 1.


class Policy:
    def __init__(self, arm, time_step=None):
        if arm not in ARMS:
            raise ValueError(arm)
        if arm == "Time-Guided" and (not time_step or time_step % 50):
            raise ValueError("Time-Guided needs a positive grid point")
        self.arm = arm
        self.time_step = time_step
        self.trigger = self.candidate = None
        self.streak = 0
        self.next_sample = 0

    def observe(self, step, state):
        if step != self.next_sample:
            raise ValueError("Missing or repeated observation")
        self.next_sample += 50
        if self.candidate is not None or self.arm.startswith("Constant"):
            return
        if self.arm == "Time-Guided":
            eligible = step == self.time_step
        else:
            if self.arm == "Norm-Guided":
                met = step >= 250 and state.train_acc >= .99 and state.norm <= 50
            else:
                # Both trailing windows must currently qualify.
                met = state.train_acc >= .99 and state.power >= .40
            self.streak = self.streak+1 if met else 0
            eligible = self.streak == 3
        if eligible:
            self.candidate = step
            if step <= LIMIT:
                self.trigger = step

    def wd(self, update):
        return at_update(update, self.arm, self.trigger)


def set_group(opt, lr, wd):
    """Mutate hyperparameters in place without rebuilding Adam moments."""
    group, = opt.param_groups
    group.update(lr=lr, weight_decay=wd)
