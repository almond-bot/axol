"""Visual servoing: a fast loop that brings a gripper onto what a camera sees.

The robot agent (:mod:`almond_axol.agent`) picks a target once, in a camera
image, and takes 2 to 6 s per step, too slow to react during a move. The
servo closes the loop on the robot instead:

- **Perception** (:mod:`.tracker`, in its own process: :mod:`.worker`).
  A segmenter (SAM 3, :mod:`.sam3`) segments the target from a point, a box
  or a text prompt in the first frame and follows it frame to frame. Each
  mask and the frame's depth give the target's top, normal and grasp axis in
  the torso frame (:mod:`.geometry`), with a confidence; a dropped target is
  prompted again from its last box.
- **Control** (:mod:`.control`, on the agent's tool thread in ``axol
  serve``). A proportional controller with clamped speeds moves the gripper
  toward the goal the estimates give, through the Teleop page's gripper jog
  (:mod:`.arm`), until it is lined up or touches, or it stops: target lost,
  a guard, the time limit, the operator's Stop.
- **The agent's side** (:mod:`.runner`): one call that runs a servo and
  returns one result.

Nothing here imports torch or loads a model until a servo starts.
"""
