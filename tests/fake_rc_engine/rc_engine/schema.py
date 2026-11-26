from dataclasses import dataclass


@dataclass
class JointDelta:
    values: tuple
    gripper: float
