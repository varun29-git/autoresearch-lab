"""Tests for multi-turn WorkspaceRepoEnv, CustomerWorldEnv, ReTerm forks, GiGPO, SWE-Lego, and AgentDiet."""
from __future__ import annotations

import unittest

from agent_rl import environment as agent_world
from spark_rl.agent_env import (
    CustomerWorldEnv,
    WorkspaceRepoEnv,
    builtin_workspace_tasks,
    fold_history_observations,
    fork_failed_episodes,
    gigpo_state_advantages,
    run_agent_episode,
)


class AgentEnvTests(unittest.TestCase):
    def test_workspace_env_security_guards_and_full_solve(self):
        task = builtin_workspace_tasks()[0]  # rate_limiter_offbyone
        env = WorkspaceRepoEnv(task)
        try:
            # 1. Path traversal rejected
            res_trav = env.execute("read_file", {"path": "../secret.txt"})
            self.assertFalse(res_trav["ok"])

            # 2. Modifying protected test file records violation & scores -1.0
            bad_env = WorkspaceRepoEnv(task)
            try:
                res_test = bad_env.execute("apply_patch", {"path": "test_limiter.py", "old_text": "self", "new_text": "x"})
                self.assertFalse(res_test["ok"])
                ev_bad = bad_env.evaluate()
                self.assertFalse(ev_bad["success"])
                self.assertLess(ev_bad["reward"], 0.0)
            finally:
                bad_env.close()

            # 3. Clean localize -> reproduce -> patch -> run_tests -> finish
            self.assertTrue(env.execute("list_files", {})["ok"])
            self.assertIn("TokenBucket", env.execute("read_file", {"path": "limiter.py"})["content"])
            fail_run = env.execute("run_tests", {})
            self.assertFalse(fail_run["ok"])

            patch_res = env.execute(
                "apply_patch",
                {
                    "path": "limiter.py",
                    "old_text": "        self.tokens = min(self.capacity, self.tokens + int(elapsed * self.rate))\n        self.last = now\n        if self.tokens > cost:",
                    "new_text": "        self.tokens = min(self.capacity, self.tokens + (elapsed * self.rate))\n        self.last = now\n        if self.tokens >= cost:",
                },
            )
            self.assertTrue(patch_res["ok"])
            pass_run = env.execute("run_tests", {})
            self.assertTrue(pass_run["ok"], pass_run)
            fin = env.execute("finish", {"summary": "Fixed integer truncation and strict inequality."})
            self.assertTrue(fin["ok"])
            ev = env.evaluate()
            self.assertTrue(ev["success"])
            self.assertGreater(ev["reward"], 1.0)
        finally:
            env.close()

    def test_multiturn_episode_swelago_reterm_gigpo_and_agentdiet(self):
        task = builtin_workspace_tasks()[0]

        def _render(msgs, _tools):
            return [10] * max(2, len(msgs))

        # Scripted turns: turn 0 hits invalid syntax (bad XML), turn 1 reproduces, turn 2 patches, turn 3 tests, turn 4 finishes
        scripted_fail_then_recover = [
            "BAD SYNTAX NO TOOL CALL",
            "<tool_call>read_file<arg_key>path</arg_key><arg_value>limiter.py</arg_value></tool_call>",
            "<tool_call>run_tests</tool_call>",
            "<tool_call>apply_patch<arg_key>path</arg_key><arg_value>limiter.py</arg_value>"
            "<arg_key>old_text</arg_key><arg_value>        self.tokens = min(self.capacity, self.tokens + int(elapsed * self.rate))\n        self.last = now\n        if self.tokens > cost:</arg_value>"
            "<arg_key>new_text</arg_key><arg_value>        self.tokens = min(self.capacity, self.tokens + (elapsed * self.rate))\n        self.last = now\n        if self.tokens >= cost:</arg_value></tool_call>",
            "<tool_call>run_tests</tool_call>",
            "<tool_call>finish<arg_key>summary</arg_key><arg_value>Done</arg_value></tool_call>",
        ]
        # Pure failing trajectory for ReTerm fork
        scripted_fail = [
            "<tool_call>read_file<arg_key>path</arg_key><arg_value>limiter.py</arg_value></tool_call>",
            "BAD SYNTAX AGAIN",
            "<tool_call>finish<arg_key>summary</arg_key><arg_value>Premature</arg_value></tool_call>",
        ]

        def _make_gen_decode(seq):
            idx = {"i": 0}
            store = {}

            def _gen(pids, _cap):
                k = idx["i"]
                idx["i"] += 1
                tok = 1000 + k
                store[tok] = seq[min(k, len(seq) - 1)]
                return {"ids": [tok, 1], "logp": [-0.1, -0.1], "finished": True}

            def _dec(ids):
                return '</think>\n'+store[ids[0]]

            return _gen, _dec

        gen_ok, dec_ok = _make_gen_decode(scripted_fail_then_recover)
        ep_ok = run_agent_episode(
            task,
            render_prompt_fn=_render,
            generate_fn=gen_ok,
            decode_fn=dec_ok,
            max_turns=8,
        )
        self.assertTrue(ep_ok.success)
        # Turn 0 had malformed syntax & recovered cleanly -> SWE-Lego masks turn 0!
        self.assertFalse(ep_ok.turns[0].train_mask)
        self.assertIn("Invalid", ep_ok.turns[0].error_feedback)
        self.assertTrue(all(t.train_mask for t in ep_ok.turns[1:]))

        gen_bad, dec_bad = _make_gen_decode(scripted_fail)
        ep_bad = run_agent_episode(
            task,
            render_prompt_fn=_render,
            generate_fn=gen_bad,
            decode_fn=dec_bad,
            max_turns=4,
        )
        self.assertFalse(ep_bad.success)

        # ReTerm recovery fork from ep_bad's failing turn using successful recovery actions
        gen_fork, dec_fork = _make_gen_decode(scripted_fail_then_recover[2:])
        forks = fork_failed_episodes(
            task,
            ep_bad,
            render_prompt_fn=_render,
            generate_fn=gen_fork,
            decode_fn=dec_fork,
            forks=1,
            max_turns=6,
        )
        self.assertEqual(len(forks), 1)
        self.assertTrue(forks[0].success)

        # GiGPO group advantage contrast
        adv_maps = gigpo_state_advantages([ep_ok, ep_bad, forks[0]])
        self.assertGreater(adv_maps[0][1], adv_maps[1][0])

        # AgentDiet folds old large tool turns while keeping last 2 verbatim
        msgs = [
            {"role": "tool", "content": "X" * 2000},
            {"role": "tool", "content": "Y" * 2000},
            {"role": "tool", "content": "Z" * 2000},
        ]
        folded = fold_history_observations(msgs, keep_recent_tools=2, max_chars=400)
        self.assertIn("[compacted", folded[0]["content"])
        self.assertEqual(len(folded[1]["content"]), 2000)
        self.assertEqual(len(folded[2]["content"]), 2000)

    def test_customer_world_adapter_snapshot(self):
        scen = agent_world.scenario(0, "hi", split="train")
        env = CustomerWorldEnv(scen)
        snap = env.snapshot_state()
        r1 = env.execute("read_policy", {})
        self.assertTrue(r1["ok"])
        h_after = env.state_hash()
        env.restore_state(snap)
        self.assertNotEqual(env.state_hash(), h_after)


if __name__ == "__main__":
    unittest.main()
