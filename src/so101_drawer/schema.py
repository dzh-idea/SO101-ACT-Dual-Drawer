"""One red leader, one yellow follower, one D435 color stream."""

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
UNITS = ("deg",) * 5 + ("percent",)
IMAGE_KEY = "observation.images.front"
