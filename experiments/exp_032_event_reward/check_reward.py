"""Regression cases for PPO reward accounting. Run with PYTHONPATH=."""
from types import SimpleNamespace
import unittest

import numpy as np

from ml.event_reward import EventReward, EventWeights, EXPLORATION_CAP_PER_ROUND, GAMMA, inventory_state
from ml.train_ppo import _reward_state
from ml.train_ppo_cuda import turn_gae
from sim.constants import CELL_FLOOR, CELL_WALL
from sim.engine import MouseState, TeamState


class RewardChecks(unittest.TestCase):
    def setUp(self):
        self.mouse = MouseState("m", "ours", 2, 1, in_spawn=False)
        self.team = TeamState("ours", mice=[self.mouse])
        grid = np.full((3, 10), CELL_WALL)
        grid[1, 1:9] = CELL_FLOOR
        distances = np.tile(np.arange(9, -1, -1), (3,1))
        self.eng = SimpleNamespace(teams={"ours": self.team}, turn_no=0, finished=False,
                                   maze=SimpleNamespace(grid=grid, dist_to_exit=distances), stationary_traps={})
        self.tracker = EventReward(self.eng, "ours")
        self.cells = [[n,1] for n in range(1,9)]
        self.eng.get_observation = lambda _: {"cells": self.cells}

    def before(self):
        self.tracker.before_step(self.eng, {"cells":self.cells, "mice":[self.mouse.to_dto()]})

    def after(self, path=()):
        before = self.tracker.totals.copy()
        self.tracker.after_step(self.eng, {"mice":[{"id":"m","path":path}]})
        return {k:v-before[k] for k,v in self.tracker.totals.items()}

    def test_inventory_cycle_and_terminal(self):
        m = self.mouse
        m.coins = 3
        base, _ = inventory_state(self.eng, self.team)
        self.assertAlmostEqual(base["coin_cargo"]+base["health"], _reward_state(self.eng,"ours",True)[1])
        self.tracker = EventReward(self.eng, "ours")
        discounted = {k:0. for k in base}
        for t in range(5):
            self.before()
            m.cheese, m.boots = ((1,1) if t % 2 == 0 else (0,0))
            m.x = 2 if t % 2 else 4
            self.eng.finished = t == 4
            parts = self.after()
            for k in base:
                discounted[k] += GAMMA ** t * (parts[k] + (parts["route_progress"] if k == "coin_cargo" else 0.))
        for k, start in base.items():
            self.assertAlmostEqual(discounted[k], -start)

    def test_separate_delivery_progress_from_pickup(self):
        self.mouse.coins = 1
        self.tracker = EventReward(self.eng, "ours")
        self.before()
        self.mouse.x += 2
        parts = self.after()
        self.assertGreater(parts["route_progress"], 0)
        self.assertLess(parts["coin_cargo"], 0)  # Only the discount on held cargo.
        self.before()
        self.mouse.coins += 1
        parts = self.after()
        self.assertEqual(parts["route_progress"], 0)
        self.assertGreater(parts["coin_cargo"], 1)

    def test_exploration_rewards_new_visibility_once_per_team(self):
        baseline = [[2, 1]]
        self.cells = baseline
        self.before()
        self.assertEqual(self.after([[3, 1], [4, 1]])["exploration"], 0)
        self.before()
        self.cells = [[2, 1], [3, 1], [4, 1], [4, 1]]
        self.assertAlmostEqual(self.after()["exploration"], 2 * self.tracker.weights.discovery_bonus)
        self.before()
        self.cells = baseline
        self.assertEqual(self.after()["exploration"], 0)
        self.before()
        self.cells = [[3, 1], [4, 1]]
        self.assertEqual(self.after()["exploration"], 0)

    def test_spawn_visibility_and_round_cap(self):
        self.tracker = EventReward(self.eng, "ours", EventWeights(discovery_bonus=4.))
        self.tracker.before_step(self.eng, {"cells": [], "mice": []})
        self.cells = [[2, 1]]
        self.assertEqual(self.after()["exploration"], 0)
        self.before()
        self.cells = [[2, 1], [3, 1], [4, 1]]
        self.assertEqual(self.after()["exploration"], EXPLORATION_CAP_PER_ROUND)
        self.before()
        self.cells.append([5, 1])
        self.assertEqual(self.after()["exploration"], 0)

    def test_idle_omitted_commands_loops_and_cap(self):
        self.before()
        self.team.last_moves = [{"mouseId":"m","action":"move","steps":4,"reason":""}]
        cycle = [[3,1],[4,1],[3,1],[2,1]]
        self.assertAlmostEqual(self.after(cycle)["unused_steps"], -0.15 * (1 - (1 - .002/.15)**5))
        self.team.last_moves = []
        for _ in range(100):
            self.before()
            self.after()
        self.assertGreater(self.tracker.totals["unused_steps"], -0.15)
        self.assertLess(self.tracker.totals["unused_steps"], -0.149)
        self.before()
        self.assertLess(self.after()["unused_steps"], 0)

    def test_tactical_wait_boxed_wounded_and_wall(self):
        self.cells = [[2,1]]
        self.before()
        self.assertEqual(self.after()["unused_steps"], 0)
        self.cells = [[i,1] for i in range(1,9)]
        self.mouse.hp = 50
        self.before()
        self.assertEqual(self.after()["unused_steps"], 0)
        self.mouse.hp = 100
        self.tracker.before_step(self.eng, {"cells":self.cells, "enemy":[{"position":[4,1]}]})
        self.assertEqual(self.after()["unused_steps"], 0)
        self.before()
        self.team.last_moves = [{"mouseId":"m","reason":"wall","steps":0}]
        parts = self.after()
        self.assertEqual(parts["walls"], -0.1)
        self.assertEqual(parts["unused_steps"], 0)

    def test_trap_death_and_recall(self):
        self.before()
        self.mouse.alive = False
        self.team.step_deaths = 1
        self.team.last_trap_events = [{"mouseId":"m","type":"hatch"}]
        parts = self.after()
        self.assertEqual(parts["traps"], -0.20)
        self.assertEqual(parts["deaths"], -1.25)
        self.assertEqual(parts["unused_steps"], 0)
        self.team.step_deaths = 0
        self.team.step_recalls = 1
        self.team.last_trap_events = []
        self.before()
        self.assertEqual(self.after()["recalls"], -1.25)

    def test_collision_penalty_is_separate_from_idle_and_wall(self):
        self.before()
        self.team.last_moves = [{"mouseId": "m", "reason": "collision", "steps": 0}]
        parts = self.after()
        self.assertAlmostEqual(parts["collisions"], -self.tracker.weights.collision_cost)
        self.assertEqual(parts["unused_steps"], 0)
        self.assertEqual(parts["walls"], 0)

    def test_official_accounting_in_real_game(self):
        import random
        from agents.archetypes import create_agent
        from sim.engine import GameEngine
        from sim.maze_gen import random_maze_config
        cfg = random_maze_config(random.Random(73), "small")
        cfg.max_turns = 120
        agents = {"test": create_agent("centralized_squad"), "opp": create_agent("assassin_pack")}
        eng = GameEngine(list(agents), cfg, seed=73)
        tracker = EventReward(eng, "test")
        team = eng.teams["test"]
        original_inventory, _ = inventory_state(eng, team)
        original_inventory["route_progress"] = 0.
        discounted_reward = 0.
        discounted_events = 0.
        for turn in range(cfg.max_turns):
            old_score = team.score
            obs = {tid: eng.get_observation(tid) for tid in agents}
            commands = {tid: agent.act(obs[tid]) for tid, agent in agents.items()}
            tracker.before_step(eng, obs["test"])
            prior = tracker.totals.copy()
            eng.step(commands)
            reward = tracker.after_step(eng, commands["test"])
            parts = {k:v - prior[k] for k,v in tracker.totals.items()}
            official = (parts["kills"] - self.tracker.weights.kill_bonus * team.step_kills + parts["delivered_coins"] +
                        parts["evacuated_mice"] + parts["expedition_penalty"])
            self.assertAlmostEqual(official, team.score - old_score)
            self.assertAlmostEqual(sum(parts.values()), 100 * reward)
            discounted_reward += GAMMA ** turn * 100 * reward
            discounted_events += GAMMA ** turn * sum(v for k,v in parts.items() if k not in original_inventory)
        self.assertAlmostEqual(discounted_reward, discounted_events - sum(original_inventory.values()))
        self.assertGreater(tracker.totals["exploration"], 0)

    def test_evacuation_entire_route_once(self):
        self.before()
        self.mouse.alive = False
        self.team.step_evac_mice, self.team.step_evac_coins = 1, 5
        parts = self.after()
        self.assertEqual(parts["delivered_coins"] + parts["evacuated_mice"], 76)
        self.assertAlmostEqual(self.tracker.delivery, 0.76)
        sparse = [(0.,False,[0.]),(0.,False,[]),(0.,False,[0.,0.]),(.76,True,[0.])]
        adv, dense_targets = turn_gae(sparse, deliveries=[0.,0.,0.,.76])
        np.testing.assert_allclose(adv,[.76*GAMMA**3,.76*GAMMA,.76*GAMMA,.76],rtol=1e-6)
        np.testing.assert_allclose(dense_targets, 0.)
        # A quarter of a payout reaches all actions directly; the critic still learns the other 75%.
        part_adv, residual = turn_gae(sparse, deliveries=[0.,0.,0.,.76/4])
        self.assertAlmostEqual(part_adv[-1], .76)
        self.assertAlmostEqual(residual[-1], .57)
        self.assertAlmostEqual(part_adv[0], .19*GAMMA**3 + .57*(GAMMA*.95)**3)
        turns = [(0.,False,[.2]),(0.,False,[]),(0.,False,[.4,.6]),(.76,True,[.1])]
        _, targets = turn_gae(turns, GAMMA, lam=1.)
        np.testing.assert_allclose(targets,[.76*GAMMA**3,.76*GAMMA,.76*GAMMA,.76],rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
