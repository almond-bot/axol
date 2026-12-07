"""Axol Agent: a Claude agent that uses Axol through tools.

The agent sees the robot through the same tools in simulation and on the real
robot, and can write code against a small SDK to build new skills.

Layout:

- :mod:`.tools` -- the tool registry: typed tools (pydantic inputs), effects,
  approvals and results. Plugins add tools here.
- :mod:`.robot` -- :class:`~.robot.Robot`, the SDK both the tools and the
  agent's own code drive (arms, grippers, base, cameras, lidar).
- :mod:`.sim` -- :class:`~.sim.SimRobot`: kinematic arms on the real IK and
  collision model, the Jelly base, grasping, and simulated cameras and lidar
  rendered from an editable :mod:`world <.worlds>`.
- :mod:`.live` -- :class:`~.live.LiveRobot`: the real robot, through
  Teleop's command target (started for the agent when nothing is running)
  and the sensor links of ``axol serve``.
- :mod:`.worlds` -- sim worlds as JSON: built-ins, saved worlds, and worlds
  built from a lidar map of a real room.
- :mod:`.skills` -- the skill library: Python functions the agent writes and
  reuses across sessions.
- :mod:`.code` -- runs agent-written Python against the robot SDK.
- :mod:`.builtin` -- the built-in tools.
- :mod:`.plugins` -- third-party tools (entry points and local files).
- :mod:`.session` -- the agent loop on the Claude API, with approvals and an
  event stream for the control panel's Agent page.
- :mod:`.mcp` -- the same tools over MCP, for Claude Code or any MCP client.
"""
