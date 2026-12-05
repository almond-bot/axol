"""IK re-solves a tick that the cost tolerance stopped before any step.

jaxls checks its relative cost tolerance on every proposal, rejected ones
too, so a first step that is rejected but barely changes the cost ends the
solve on the seed. With an arm pressed against the body that happened on
isolated ticks mid-motion, and each one read as a stutter.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

import almond_axol.kinematics.solver as solver_mod
from almond_axol.kinematics.config import KinematicsConfig
from almond_axol.kinematics.solver import KinematicsSolver


class NoProgressRetryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.solver = KinematicsSolver(KinematicsConfig())
        cls.q = np.asarray(cls.solver.to_pyroki_order(np.zeros(14)), np.float32)
        cls.q[3] = cls.q[10] = 0.8
        cls.q = np.asarray(cls.solver.from_pyroki_order(cls.q), np.float32)

    def _run(self, first_moves: bool, first_cost: tuple[float, float]):
        """Solve once with a fake solve; returns (tolerances seen, q out)."""
        seen: list[float] = []
        seed = jnp.asarray(self.solver.to_pyroki_order(self.q), jnp.float32)

        def fake(*args, **_kw):
            # (..., max_iterations, cost_tolerance, lambda_initial,
            #  lambda_factor, collision_on, link_shift)
            tol = float(args[-5])
            seen.append(tol)
            history = np.full(9, first_cost[1], np.float32)
            history[0] = first_cost[0]
            if tol > 0.0 and not first_moves:
                return seed, jnp.asarray(history)
            history[1:] = first_cost[0] * 0.5
            return seed + 0.01, jnp.asarray(history)

        (lp, lr), (rp, rr) = self.solver.fk(self.q)
        with patch.object(solver_mod, "_SOLVE_IK", fake):
            q_out = self.solver.ik(self.q, left_pose=(lp, lr), right_pose=(rp, rr))
        return seen, np.asarray(q_out)

    def test_a_rejected_first_step_that_stopped_the_solve_is_retried(self) -> None:
        seen, q_out = self._run(first_moves=False, first_cost=(10.0, 10.0005))
        tol = self.solver.config.cost_tolerance
        self.assertGreater(tol, 0.0)
        self.assertEqual(seen, [tol, 0.0])
        self.assertFalse(np.array_equal(q_out, self.q))

    def test_a_solve_that_moved_is_not_retried(self) -> None:
        seen, q_out = self._run(first_moves=True, first_cost=(10.0, 5.0))
        self.assertEqual(seen, [self.solver.config.cost_tolerance])
        self.assertFalse(np.array_equal(q_out, self.q))


if __name__ == "__main__":
    unittest.main()
