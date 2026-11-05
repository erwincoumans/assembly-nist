"""A trained policy on a real arm, without hardware code: runner.py (the policy as a controller: measured joints and a
perceived part pose in, joint targets and the gripper's command out, as the simulation computes them) and
perception.py (part poses from a camera tracker riding on the gripper, as the simulation's perception profiles give
them in training). The hardware loop that uses them (the arm's drives, its feedback, the tracker's stream) lives with
the robot's code."""
