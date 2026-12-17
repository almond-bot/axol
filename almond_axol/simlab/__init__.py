"""A physics simulator the chat agent's own tools run in.

The other simulators here move the arms and render cameras. This one also has
contact: things can be gripped, pushed, bent and opened, so a whole task can be
tried without a robot. Nothing on the robot imports this package.

What is simulated, and what is the robot's own code:

- :mod:`.robot_model` turns the robot's URDF into a MuJoCo model, and
  :mod:`.world` steps it: the motors' gains, friction and limits, the grippers,
  the lift and the base, and the joint torques the robot would measure.
- :mod:`.cameras` renders the head and wrist cameras (image and depth, with
  each camera's noise) in a process of its own and writes them where the
  robot's cameras write theirs. The 3D scene (``scene/worker.py``,
  ``serve/scene_link.SceneHub``) reads them there unchanged.
- :mod:`.session` is the Teleop session (``jog.session.JogSession``) on that
  world, :mod:`.nav` the map's navigation, and :mod:`.segmenter` the vision
  model, answered from the renderer's own masks with mistakes of its own.
- :mod:`.scenes` has the tasks, each with a check of the physics at the end.
- :mod:`.server` runs all of it in one process with ``AgentChat`` and
  ``RobotTools``, and :mod:`.cli` drives it from a shell::

      python -m almond_axol.simlab start desk --seed 1
      python -m almond_axol.simlab tools
      python -m almond_axol.simlab tool look '{"camera": "overhead"}'
      python -m almond_axol.simlab score
      python -m almond_axol.simlab stop
"""
