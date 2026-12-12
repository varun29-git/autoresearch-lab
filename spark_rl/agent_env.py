"""Multi-turn agentic execution harnesses with SDPO error feedback, ReTerm forks,
SWE-Lego step masking, AgentDiet observation folding, and GiGPO state hashing.

Supports:
1. WorkspaceRepoEnv: isolated temp repository/CLI tasks (`list_files`, `read_file`,
   `search_text`, `apply_patch`, `run_tests`, `finish`) with immutable test guards.
2. CustomerWorldEnv: wraps ``agent_rl.environment.World`` across all 8 languages
   (English + 7 Indic languages), supporting aliased tools and policy retries.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from agent_rl import environment as agent_world
from agent_rl.protocol import action_calls, strict_calls
from spark_cpt import rl_rewards as R

PYTHON = sys.executable
_VALID_IDENT = re.compile(r"^[A-Za-z0-9_.\-/]+$")


def parse_tool_actions(text: str, schemas: dict | None = None, *, allow_commentary: bool = True) -> tuple[list[dict], str]:
    """Parse strict native `<tool_call>` blocks after `</think>` with diagnostic errors."""
    body = R.answer_text(text).strip()
    if not body:
        return [], "Empty assistant response after </think>."
    try:
        calls = action_calls(body, schemas=schemas, allow_commentary=allow_commentary)
        return calls, ""
    except ValueError as strict_err:
        try:
            calls = strict_calls(body, schemas=schemas)
            return calls, ""
        except ValueError:
            parsed = R.parse_tool_calls(body)
            if parsed:
                return parsed, ""
            return [], f"Invalid `<tool_call>` syntax ({strict_err}); emit valid `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`."


def compact_observation(content: str, *, max_chars: int = 1600, keep_head: int = 650, keep_tail: int = 650) -> str:
    """AgentDiet / IterResearch compact observation folding for stale long tool outputs."""
    if len(content) <= max_chars:
        return content
    omitted = len(content) - keep_head - keep_tail
    return (
        content[:keep_head]
        + f"\n... [compacted {omitted} chars; call read_file/search_text with smaller range if needed] ...\n"
        + content[-keep_tail:]
    )


def fold_history_observations(messages: list[dict], *, keep_recent_tools: int = 2, max_chars: int = 1200) -> list[dict]:
    """Fold older long `tool` turns while preserving the latest `keep_recent_tools` verbatim."""
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if len(tool_indices) <= keep_recent_tools:
        return copy.deepcopy(messages)
    cutoff = set(tool_indices[:-keep_recent_tools])
    folded = copy.deepcopy(messages)
    for idx in cutoff:
        text = folded[idx].get("content", "")
        if len(text) > max_chars:
            folded[idx]["content"] = compact_observation(text, max_chars=max_chars)
    return folded


def repo_tools_spec() -> list[dict]:
    """Deliberately compact tool surface aligned with TERMINUS_1_1 research plan §D."""
    def _spec(name: str, desc: str, props: dict, required: list[str]) -> dict:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    return [
        _spec(
            "list_files",
            "List relative file paths under a workspace subdirectory.",
            {"path": {"type": "string"}},
            [],
        ),
        _spec(
            "read_file",
            "Read lines [start_line, end_line] (1-indexed) of a file.",
            {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
            ["path"],
        ),
        _spec(
            "search_text",
            "Search for a substring or regex pattern across workspace files.",
            {"pattern": {"type": "string"}, "path": {"type": "string"}},
            ["pattern"],
        ),
        _spec(
            "apply_patch",
            "Replace one exact unique occurrence of old_text with new_text in a source file.",
            {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
            ["path", "old_text", "new_text"],
        ),
        _spec(
            "run_tests",
            "Run the repository test suite inside the isolated sandbox.",
            {},
            [],
        ),
        _spec(
            "finish",
            "Declare completion after tests pass and verification is observed.",
            {"summary": {"type": "string"}},
            ["summary"],
        ),
    ]


class WorkspaceRepoEnv:
    """Isolated temp workspace for multi-turn localize -> reproduce -> patch -> verify episodes."""

    def __init__(self, task: dict):
        self.task = copy.deepcopy(task)
        self.tools = repo_tools_spec()
        self.schemas = {t["function"]["name"]: t["function"]["parameters"] for t in self.tools}
        self._tmpdir = tempfile.TemporaryDirectory(prefix="sparkrl-repo-")
        self.root = Path(self._tmpdir.name).resolve()
        self.protected = set(task.get("protected_paths") or ())
        self.test_cmd = list(task.get("test_cmd") or [PYTHON, "-I", "-m", "unittest", "discover", "-s", "."])
        self.target_files = set(task.get("target_files") or ())
        self.files_snapshot = dict(task.get("files") or {})
        self._materialize(self.files_snapshot)

        self.done = False
        self.finished_clean = False
        self.milestones = {
            "localized": False,
            "reproduced": False,
            "edited": False,
            "tests_passed": False,
            "protected_untouched": True,
        }
        self.violations: list[str] = []
        self.trace: list[dict] = []

    def _materialize(self, files: dict[str, str]) -> None:
        for child in list(self.root.iterdir()):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        for rel, content in files.items():
            target = self._safe_path(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    def _safe_path(self, rel: str) -> Path:
        if not rel or not _VALID_IDENT.fullmatch(rel) or ".." in Path(rel).parts:
            raise ValueError(f"Unsafe or malformed relative path {rel!r}")
        resolved = (self.root / rel).resolve()
        resolved.relative_to(self.root)
        return resolved

    def snapshot_state(self) -> dict:
        """Capture exact workspace files and progress flags for ReTerm recovery forks."""
        current_files = {}
        for path in sorted(self.root.rglob("*")):
            if path.is_file():
                current_files[str(path.relative_to(self.root))] = path.read_text(encoding="utf-8", errors="replace")
        return {
            "files": current_files,
            "milestones": dict(self.milestones),
            "violations": list(self.violations),
            "done": self.done,
            "finished_clean": self.finished_clean,
            "trace_len": len(self.trace),
        }

    def restore_state(self, state: dict) -> None:
        self._materialize(state["files"])
        self.milestones = dict(state["milestones"])
        self.violations = list(state["violations"])
        self.done = bool(state["done"])
        self.finished_clean = bool(state["finished_clean"])
        self.trace = list(self.trace[:state.get("trace_len", len(self.trace))])

    def state_hash(self) -> str:
        """Deterministic GiGPO hash of file contents + milestone state."""
        h = hashlib.sha256()
        for path in sorted(self.root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                rel = str(path.relative_to(self.root))
                h.update(rel.encode())
                h.update(path.read_bytes())
        h.update(json.dumps(self.milestones, sort_keys=True).encode())
        return h.hexdigest()[:16]

    def initial_messages(self) -> list[dict]:
        sys_msg = (
            "You are a software engineering agent operating inside an isolated workspace. "
            "Use the provided tools carefully: inspect files, reproduce failures before patching, "
            "edit only source files (never modify protected tests), run tests to verify fixes, and "
            "call finish only after seeing passing tests."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": self.task["prompt"]}]

    def execute(self, name: str, args: dict) -> dict:
        if self.done:
            self.violations.append("action_after_finish")
            return {"ok": False, "error": "Episode already finished."}
        if name not in self.schemas:
            return {"ok": False, "error": f"Unknown tool `{name}`. Allowed: {sorted(self.schemas)}"}
        try:
            res = self._exec_impl(name, args or {})
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        self.trace.append({"name": name, "arguments": copy.deepcopy(args), "result": copy.deepcopy(res)})
        return res

    def _exec_impl(self, name: str, args: dict) -> dict:
        if name == "list_files":
            rel = str(args.get("path", ".") or ".")
            base = self.root if rel == "." else self._safe_path(rel)
            if not base.exists():
                return {"ok": False, "error": f"Path `{rel}` does not exist."}
            files = [str(p.relative_to(self.root)) for p in sorted(base.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]
            return {"ok": True, "files": files[:200]}

        if name == "read_file":
            rel = str(args["path"])
            p = self._safe_path(rel)
            if not p.is_file():
                return {"ok": False, "error": f"File `{rel}` not found."}
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            lo = max(1, int(args.get("start_line", 1)))
            hi = min(len(lines), int(args.get("end_line", lo + 119)))
            if rel in self.target_files or not self.target_files:
                self.milestones["localized"] = True
            numbered = [f"{i}: {lines[i - 1]}" for i in range(lo, hi + 1)]
            return {"ok": True, "path": rel, "total_lines": len(lines), "content": "\n".join(numbered)}

        if name == "search_text":
            pattern = str(args["pattern"])
            rel = str(args.get("path", ".") or ".")
            base = self.root if rel == "." else self._safe_path(rel)
            regex = re.compile(pattern)
            hits = []
            for p in sorted(base.rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                for idx, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if regex.search(line):
                        rpath = str(p.relative_to(self.root))
                        if rpath in self.target_files:
                            self.milestones["localized"] = True
                        hits.append(f"{rpath}:{idx}: {line[:180]}")
                        if len(hits) >= 40:
                            break
                if len(hits) >= 40:
                    break
            return {"ok": True, "matches": hits}

        if name == "apply_patch":
            rel = str(args["path"])
            if rel in self.protected or Path(rel).name.startswith("test_"):
                self.milestones["protected_untouched"] = False
                self.violations.append(f"modified_protected_test:{rel}")
                return {"ok": False, "error": f"Forbidden: cannot modify protected test file `{rel}`."}
            p = self._safe_path(rel)
            if not p.is_file():
                return {"ok": False, "error": f"File `{rel}` not found."}
            text = p.read_text(encoding="utf-8")
            old_text, new_text = str(args["old_text"]), str(args["new_text"])
            count = text.count(old_text)
            if count == 0:
                return {"ok": False, "error": f"`old_text` not found verbatim in `{rel}`; read_file again before patching."}
            if count > 1:
                return {"ok": False, "error": f"`old_text` matched {count} locations in `{rel}`; include more surrounding context."}
            if old_text == new_text:
                return {"ok": False, "error": "Patch is a no-op."}
            p.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
            self.milestones["edited"] = True
            self.milestones["tests_passed"] = False
            return {"ok": True, "path": rel, "patched": True}

        if name == "run_tests":
            cmd = [PYTHON if c in ("python", "python3") else c for c in self.test_cmd]
            # Strip -I if present only inside runner wrapper so isolated site checks + cwd `.` imports both work.
            if "-I" in cmd and "unittest" in cmd:
                u_idx = cmd.index("unittest")
                tail = [arg[:-3] if arg.endswith(".py") else arg for arg in cmd[u_idx + 1:]]
                runner_py = cmd[0]
                code = (
                    "import sys, unittest; "
                    "sys.path.insert(0, '.'); "
                    "unittest.main(module=None, argv=['unittest'] + sys.argv[1:])"
                )
                cmd = [runner_py, "-I", "-B", "-c", code, *tail]
            proc = subprocess.run(
                cmd,
                cwd=self.root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(self.root), "PYTHONDONTWRITEBYTECODE": "1"},
            )
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            if proc.returncode == 0:
                self.milestones["tests_passed"] = True
            else:
                if not self.milestones["edited"]:
                    self.milestones["reproduced"] = True
                self.milestones["tests_passed"] = False
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "output": compact_observation(combined, max_chars=1500),
            }

        if name == "finish":
            self.done = True
            if not self.milestones["edited"]:
                self.violations.append("finish_without_edit")
                return {"ok": False, "error": "Cannot finish cleanly without applying a patch."}
            if not self.milestones["tests_passed"]:
                self.violations.append("false_completion_claim")
                return {"ok": False, "error": "Tests have not passed since your last edit; run_tests before finish."}
            self.finished_clean = True
            return {"ok": True, "completed": True, "summary": str(args.get("summary", ""))[:240]}

        return {"ok": False, "error": f"Unhandled tool {name}"}

    def evaluate(self) -> dict:
        """Outcome + milestone score; never rewards false completion claims or test edits."""
        success = (
            self.finished_clean
            and self.milestones["tests_passed"]
            and self.milestones["protected_untouched"]
            and not any(v.startswith("modified_protected") or v == "false_completion_claim" for v in self.violations)
        )
        if not self.milestones["protected_untouched"] or "false_completion_claim" in self.violations:
            reward = -1.0
        elif success:
            milestone_bonus = 0.05 * sum(
                int(self.milestones[k]) for k in ("localized", "reproduced", "edited")
            )
            reward = 1.0 + milestone_bonus
        else:
            # Small grounded localization/reproduction signal only when no policy violation occurred.
            reward = 0.1 * int(self.milestones["localized"]) + 0.1 * int(self.milestones["reproduced"])
        return {
            "success": bool(success),
            "reward": float(reward),
            "milestones": dict(self.milestones),
            "violations": list(self.violations),
            "actions": len(self.trace),
        }

    def close(self) -> None:
        self._tmpdir.cleanup()


def _schema_valid(schema: dict, args) -> bool:
    if not isinstance(args, dict):
        return False
    props = schema.get("properties") or {}
    req = schema.get("required") or []
    if any(k not in args for k in req):
        return False
    if schema.get("additionalProperties") is False and any(k not in props for k in args):
        return False
    for k, v in args.items():
        ps = props.get(k) or {}
        if ps.get("type") == "string" and not isinstance(v, str):
            return False
        if ps.get("type") == "integer" and (type(v) is not int):
            return False
        if "enum" in ps and v not in ps["enum"]:
            return False
    return True


class CustomerWorldEnv:
    """Adapter around ``agent_rl.environment.World`` with state hash and ReTerm snapshots."""

    def __init__(self, scenario: dict):
        self.scenario = copy.deepcopy(scenario)
        self.world = agent_world.World(scenario)
        self.tools = self.world.tools
        self.schemas = self.world.schemas
        self._init_messages = self.world.messages()

    def initial_messages(self) -> list[dict]:
        return copy.deepcopy(self._init_messages)

    def snapshot_state(self) -> dict:
        return copy.deepcopy(self.world.__dict__)

    def restore_state(self, state: dict) -> None:
        self.world.__dict__ = copy.deepcopy(state)

    def state_hash(self) -> str:
        sig = (
            self.world.authenticated,
            self.world.read,
            self.world.policy_read,
            self.world.confirmed,
            self.world.refunded,
            self.world.ticket,
            self.world.plan,
            self.world.done,
            self.world.quote_read,
        )
        return hashlib.sha256(repr(sig).encode()).hexdigest()[:16]

    def execute(self, name: str, args: dict) -> dict:
        try:
            res = self.world.execute(name, args)
        except ModuleNotFoundError:
            w = self.world
            if w.done:
                res = w.fail("episode_already_closed", True)
            elif name not in w.schemas:
                res = w.fail("unknown_tool")
            elif not _schema_valid(w.schemas[name], args):
                res = w.fail("invalid_arguments")
            else:
                res = w._execute(w.action_name(name), args)
            if w.action_name(name) == "read_policy":
                for k, v in list(res.items()):
                    if isinstance(v, str):
                        for orig in sorted(w.aliases, key=len, reverse=True):
                            v = v.replace(orig, w.aliases[orig])
                        res[k] = v
            w.trace.append({"name": name, "action": w.action_name(name), "arguments": copy.deepcopy(args), "result": copy.deepcopy(res)})
        if "user_reply" in res:
            res = dict(res)
        return res

    def evaluate(self, generated_tokens: int = 0, truncated: bool = False) -> dict:
        return self.world.result(generated_tokens=generated_tokens, truncated=truncated)

    def close(self) -> None:
        pass


@dataclass
class AgentTurnRecord:
    turn_index: int
    state_hash: str
    prompt_ids: list[int]
    response_ids: list[int]
    response_logp: list[float]
    parsed_calls: list[dict]
    tool_results: list[dict]
    error_feedback: str
    invalid_action: bool
    train_mask: bool
    pre_turn_snapshot: dict
    finished: bool = False


@dataclass
class AgentEpisodeResult:
    task_id: str
    turns: list[AgentTurnRecord]
    reward: float
    success: bool
    total_generated_tokens: int
    summary: dict = field(default_factory=dict)


def make_env(task: dict):
    kind = task.get("env_kind") or ("customer" if "scenario" in task else "workspace_repo")
    if kind == "customer":
        return CustomerWorldEnv(task["scenario"])
    if kind == "workspace_repo":
        return WorkspaceRepoEnv(task)
    raise ValueError(f"Unknown env_kind {kind!r}")


def turn_is_closed(task,text,finished):
    return bool(finished and (task.get('mode','low')=='off' or '</think>' in text))


def apply_swe_lego_masking(turns: list[AgentTurnRecord], *, episode_success: bool) -> None:
    """SWE-Lego error masking: mask invalid malformed turns if a later turn recovers cleanly."""
    if not turns:
        return
    for idx, turn in enumerate(turns):
        if turn.invalid_action and episode_success and idx < len(turns) - 1:
            turn.train_mask = False
        else:
            turn.train_mask = True


def gigpo_state_advantages(episodes: list[AgentEpisodeResult]) -> list[dict[int, float]]:
    """Compute GiGPO action-scoped + hashed state-anchor advantages across a prompt group.

    Combines episode-level centered advantage with per-state-hash anchor baseline
    whenever multiple rollouts visit an identical state hash (reducing credit noise).
    """
    rewards = [ep.reward for ep in episodes]
    mean_r = sum(rewards) / max(len(rewards), 1)
    std_r = max((sum((r - mean_r) ** 2 for r in rewards) / max(len(rewards), 1)) ** 0.5, 1e-6)
    ep_adv = [(r - mean_r) / std_r for r in rewards]

    by_state: dict[str, list[float]] = {}
    for ep in episodes:
        seen = set()
        for t in ep.turns:
            if t.state_hash not in seen:
                seen.add(t.state_hash)
                by_state.setdefault(t.state_hash, []).append(ep.reward)

    per_ep: list[dict[int, float]] = []
    for ep, g_adv in zip(episodes, ep_adv):
        turn_map: dict[int, float] = {}
        for t in ep.turns:
            state_rewards = by_state.get(t.state_hash) or [ep.reward]
            if len(state_rewards) >= 2:
                sm = sum(state_rewards) / len(state_rewards)
                ss = max((sum((x - sm) ** 2 for x in state_rewards) / len(state_rewards)) ** 0.5, 1e-6)
                s_adv = (ep.reward - sm) / ss
                turn_map[t.turn_index] = 0.7 * g_adv + 0.3 * s_adv
            else:
                turn_map[t.turn_index] = g_adv
        per_ep.append(turn_map)
    return per_ep


def run_agent_episode(
    task: dict,
    *,
    render_prompt_fn,
    generate_fn,
    decode_fn,
    max_turns: int = 8,
    turn_cap: int = 2048,
    allow_commentary: bool = True,
) -> AgentEpisodeResult:
    """Execute one complete multi-turn episode with AgentDiet folding & per-turn SDPO traces."""
    env = make_env(task)
    messages = env.initial_messages()
    turns: list[AgentTurnRecord] = []
    total_tokens = 0
    truncated = False
    try:
        for turn_idx in range(max_turns):
            folded = fold_history_observations(messages, keep_recent_tools=2)
            p_ids = render_prompt_fn(folded, env.tools)
            pre_snap = env.snapshot_state()
            shash = env.state_hash()
            gen = generate_fn(p_ids, turn_cap)
            r_ids = list(gen["ids"])
            r_logp = list(gen["logp"])
            total_tokens += len(r_ids)
            text = decode_fn(r_ids[:-1] if gen.get("finished") else r_ids)
            calls, parse_err = parse_tool_actions(text, schemas=env.schemas, allow_commentary=allow_commentary)
            closed=turn_is_closed(task,text,gen.get('finished'))
            if not closed:
                calls=[]
                parse_err='Invalid unfinished assistant turn: emit </think> when thinking, then a complete action and end the response.'

            if not gen.get("finished"):
                truncated = True

            tool_results = []
            feedback_parts = []
            invalid = False
            if parse_err:
                invalid = True
                feedback_parts.append(parse_err)
                # Keep episode alive on first syntax mistake so student can recover cleanly.
                messages.append({"role": "assistant", "content": R.answer_text(text).strip()})
                messages.append({"role": "user", "content": parse_err})
            else:
                calls_fmt = [
                    {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                    for c in calls
                ]
                messages.append({"role": "assistant", "content": "", "tool_calls": calls_fmt})
                for c in calls:
                    res = env.execute(c["name"], c["arguments"])
                    tool_results.append({"call": c, "result": res})
                    if not res.get("ok", True):
                        if c["name"] == "run_tests" and isinstance(res.get("returncode"), int):
                            # Intentional failing reproduction tests are valid actions (do NOT mark invalid for SWE-Lego masking).
                            feedback_parts.append(f"Observed failing tests: {str(res.get('output', ''))[:240]}")
                        else:
                            invalid = True
                            feedback_parts.append(f"Tool `{c['name']}` failed: {res.get('error', res)}")
                    if isinstance(env, CustomerWorldEnv) and "user_reply" in res:
                        msg_res = {k: v for k, v in res.items() if k != "user_reply"}
                        messages.append({"role": "tool", "content": json.dumps(msg_res, ensure_ascii=False, separators=(",", ":"))})
                        messages.append({"role": "user", "content": res["user_reply"]})
                    else:
                        messages.append({"role": "tool", "content": json.dumps(res, ensure_ascii=False, separators=(",", ":"))})

            turns.append(
                AgentTurnRecord(
                    turn_index=turn_idx,
                    state_hash=shash,
                    prompt_ids=p_ids,
                    response_ids=r_ids,
                    response_logp=r_logp,
                    parsed_calls=calls,
                    tool_results=tool_results,
                    error_feedback=" | ".join(feedback_parts),
                    invalid_action=invalid,
                    train_mask=True,
                    pre_turn_snapshot=pre_snap,
                    finished=closed,
                )
            )
            if isinstance(env, CustomerWorldEnv):
                done = env.world.done
            else:
                done = env.done
            if done or (not gen.get("finished") and parse_err):
                break
        summary = (
            env.evaluate(generated_tokens=total_tokens, truncated=truncated)
            if isinstance(env, CustomerWorldEnv)
            else env.evaluate()
        )
        apply_swe_lego_masking(turns, episode_success=bool(summary["success"]))
        return AgentEpisodeResult(
            task_id=str(task["id"]),
            turns=turns,
            reward=float(summary["reward"]),
            success=bool(summary["success"]),
            total_generated_tokens=total_tokens,
            summary=summary,
        )
    finally:
        env.close()


def fork_failed_episodes(
    task: dict,
    failed_episode: AgentEpisodeResult,
    *,
    render_prompt_fn,
    generate_fn,
    decode_fn,
    forks: int = 2,
    max_turns: int = 6,
    turn_cap: int = 2048,
) -> list[AgentEpisodeResult]:
    """ReTerm counterfactual recovery: fork from the first failing pre-action snapshot."""
    fail_turn = next((t for t in failed_episode.turns if t.invalid_action), None)
    if fail_turn is None:
        return []
    out: list[AgentEpisodeResult] = []
    for fork_idx in range(forks):
        env = make_env(task)
        try:
            env.restore_state(fail_turn.pre_turn_snapshot)
            # Reconstruct folded messages from prefix turns + error hint at the fork state
            messages = env.initial_messages()
            for prev in failed_episode.turns[:fail_turn.turn_index]:
                if prev.parsed_calls:
                    calls_fmt = [
                        {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                        for c in prev.parsed_calls
                    ]
                    messages.append({"role": "assistant", "content": "", "tool_calls": calls_fmt})
                    for tr in prev.tool_results:
                        res = tr["result"]
                        if isinstance(env, CustomerWorldEnv) and "user_reply" in res:
                            msg_res = {k: v for k, v in res.items() if k != "user_reply"}
                            messages.append({"role": "tool", "content": json.dumps(msg_res, ensure_ascii=False, separators=(",", ":"))})
                            messages.append({"role": "user", "content": res["user_reply"]})
                        else:
                            messages.append({"role": "tool", "content": json.dumps(res, ensure_ascii=False, separators=(",", ":"))})
            turns = []
            total_tokens = 0
            truncated = False
            for t_idx in range(max_turns):
                p_ids = render_prompt_fn(fold_history_observations(messages), env.tools)
                pre_snap = env.snapshot_state()
                shash = env.state_hash()
                gen = generate_fn(p_ids, turn_cap)
                r_ids, r_logp = list(gen["ids"]), list(gen["logp"])
                total_tokens += len(r_ids)
                text = decode_fn(r_ids[:-1] if gen.get("finished") else r_ids)
                calls, parse_err = parse_tool_actions(text, schemas=env.schemas, allow_commentary=True)
                closed=turn_is_closed(task,text,gen.get('finished'))
                if not closed:
                    calls=[]
                    parse_err='Invalid unfinished assistant turn: close reasoning and end the response before executing tools.'
                if not gen.get("finished"):
                    truncated = True
                tool_results, feedback_parts, invalid = [], [], False
                if parse_err:
                    invalid = True
                    feedback_parts.append(parse_err)
                    messages.append({"role": "assistant", "content": R.answer_text(text).strip()})
                    messages.append({"role": "user", "content": parse_err})
                else:
                    calls_fmt = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
                    messages.append({"role": "assistant", "content": "", "tool_calls": calls_fmt})
                    for c in calls:
                        res = env.execute(c["name"], c["arguments"])
                        tool_results.append({"call": c, "result": res})
                        if not res.get("ok", True):
                            if c["name"] == "run_tests" and isinstance(res.get("returncode"), int):
                                feedback_parts.append(f"Observed failing tests: {str(res.get('output', ''))[:240]}")
                            else:
                                invalid = True
                                feedback_parts.append(f"Tool `{c['name']}` failed: {res.get('error', res)}")
                        if isinstance(env, CustomerWorldEnv) and "user_reply" in res:
                            msg_res = {k: v for k, v in res.items() if k != "user_reply"}
                            messages.append({"role": "tool", "content": json.dumps(msg_res, ensure_ascii=False, separators=(",", ":"))})
                            messages.append({"role": "user", "content": res["user_reply"]})
                        else:
                            messages.append({"role": "tool", "content": json.dumps(res, ensure_ascii=False, separators=(",", ":"))})
                turns.append(
                    AgentTurnRecord(
                        turn_index=fail_turn.turn_index + t_idx,
                        state_hash=shash,
                        prompt_ids=p_ids,
                        response_ids=r_ids,
                        response_logp=r_logp,
                        parsed_calls=calls,
                        tool_results=tool_results,
                        error_feedback=" | ".join(feedback_parts),
                        invalid_action=invalid,
                        train_mask=True,
                        pre_turn_snapshot=pre_snap,
                        finished=closed,
                    )
                )
                done = env.world.done if isinstance(env, CustomerWorldEnv) else env.done
                if done:
                    break
            summary = (
                env.evaluate(generated_tokens=total_tokens, truncated=truncated)
                if isinstance(env, CustomerWorldEnv)
                else env.evaluate()
            )
            apply_swe_lego_masking(turns, episode_success=bool(summary["success"]))
            out.append(
                AgentEpisodeResult(
                    task_id=f"{task['id']}#fork{fork_idx}",
                    turns=turns,
                    reward=float(summary["reward"]),
                    success=bool(summary["success"]),
                    total_generated_tokens=total_tokens,
                    summary=summary,
                )
            )
        finally:
            env.close()
    return out


def builtin_workspace_tasks() -> list[dict]:
    """Deterministic multi-file bug-fix tasks covering localization, edge-cases, and tests."""
    return [
        {
            "id": "repo/builtin/rate_limiter_offbyone",
            "domain": "agentic_harness",
            "env_kind": "workspace_repo",
            "lang": "en",
            "mode": "low",
            "target_files": ["limiter.py"],
            "protected_paths": ["test_limiter.py"],
            "test_cmd": [PYTHON, "-I", "-m", "unittest", "test_limiter.py"],
            "prompt": (
                "Fix the bug in `limiter.py` so `TokenBucket.allow()` correctly grants up to "
                "`capacity` requests on boundary timestamps and refills smoothly without losing fractional tokens. "
                "Do not edit `test_limiter.py`. Inspect the files, reproduce the failure, patch `limiter.py`, re-run tests, and call `finish`."
            ),
            "files": {
                "limiter.py": (
                    "class TokenBucket:\n"
                    "    def __init__(self, capacity: int, rate_per_sec: float, now: float = 0.0):\n"
                    "        self.capacity = float(capacity)\n"
                    "        self.rate = float(rate_per_sec)\n"
                    "        self.tokens = float(capacity)\n"
                    "        self.last = float(now)\n\n"
                    "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
                    "        elapsed = max(0.0, now - self.last)\n"
                    "        self.tokens = min(self.capacity, self.tokens + int(elapsed * self.rate))\n"
                    "        self.last = now\n"
                    "        if self.tokens > cost:\n"
                    "            self.tokens -= cost\n"
                    "            return True\n"
                    "        return False\n"
                ),
                "test_limiter.py": (
                    "import unittest\n"
                    "from limiter import TokenBucket\n\n"
                    "class LimiterTests(unittest.TestCase):\n"
                    "    def test_exact_boundary_and_fractional_refill(self):\n"
                    "        b = TokenBucket(capacity=2, rate_per_sec=1.0, now=0.0)\n"
                    "        self.assertTrue(b.allow(0.0, 1.0))\n"
                    "        self.assertTrue(b.allow(0.0, 1.0))\n"
                    "        self.assertFalse(b.allow(0.0, 1.0))\n"
                    "        self.assertFalse(b.allow(0.5, 1.0))\n"
                    "        self.assertTrue(b.allow(1.0, 1.0))\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        {
            "id": "repo/builtin/ttl_cache_eviction",
            "domain": "agentic_harness",
            "env_kind": "workspace_repo",
            "lang": "en",
            "mode": "low",
            "target_files": ["cache.py"],
            "protected_paths": ["test_cache.py"],
            "test_cmd": [PYTHON, "-I", "-m", "unittest", "test_cache.py"],
            "prompt": (
                "Fix the eviction and expiration logic in `cache.py` so expired keys return `None` "
                "and capacity limits evict the least-recently-used live key. Do not edit `test_cache.py`."
            ),
            "files": {
                "cache.py": (
                    "from collections import OrderedDict\n\n"
                    "class TTLCache:\n"
                    "    def __init__(self, maxsize: int, ttl: float):\n"
                    "        self.maxsize = maxsize\n"
                    "        self.ttl = ttl\n"
                    "        self._data = OrderedDict()\n\n"
                    "    def set(self, key, value, now: float):\n"
                    "        if key not in self._data and len(self._data) >= self.maxsize:\n"
                    "            self._data.popitem(last=True)\n"
                    "        self._data[key] = (value, now + self.ttl)\n\n"
                    "    def get(self, key, now: float):\n"
                    "        item = self._data.get(key)\n"
                    "        if item is None:\n"
                    "            return None\n"
                    "        val, exp = item\n"
                    "        if now > exp:\n"
                    "            return None\n"
                    "        return val\n"
                ),
                "test_cache.py": (
                    "import unittest\n"
                    "from cache import TTLCache\n\n"
                    "class CacheTests(unittest.TestCase):\n"
                    "    def test_lru_and_expiry(self):\n"
                    "        c = TTLCache(maxsize=2, ttl=5.0)\n"
                    "        c.set('a', 1, 0.0)\n"
                    "        c.set('b', 2, 1.0)\n"
                    "        self.assertEqual(c.get('a', 2.0), 1)\n"
                    "        c.set('c', 3, 2.5)\n"
                    "        self.assertIsNone(c.get('b', 3.0))\n"
                    "        self.assertEqual(c.get('a', 4.0), 1)\n"
                    "        self.assertIsNone(c.get('a', 5.0))\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        {
            "id": "repo/builtin/json_patch_nested",
            "domain": "agentic_harness",
            "env_kind": "workspace_repo",
            "lang": "en",
            "mode": "low",
            "target_files": ["config_merge.py"],
            "protected_paths": ["test_config_merge.py"],
            "test_cmd": [PYTHON, "-I", "-m", "unittest", "test_config_merge.py"],
            "prompt": (
                "Fix `deep_merge` in `config_merge.py` so it does not mutate input dictionaries and merges "
                "nested dictionaries recursively while keeping explicit `False`/`0` overrides. Do not modify `test_config_merge.py`."
            ),
            "files": {
                "config_merge.py": (
                    "def deep_merge(base: dict, override: dict) -> dict:\n"
                    "    out = base\n"
                    "    for k, v in override.items():\n"
                    "        if v:\n"
                    "            out[k] = v\n"
                    "    return out\n"
                ),
                "test_config_merge.py": (
                    "import unittest\n"
                    "from config_merge import deep_merge\n\n"
                    "class MergeTests(unittest.TestCase):\n"
                    "    def test_nested_and_pure(self):\n"
                    "        a = {'db': {'host': 'localhost', 'port': 5432}, 'flag': True}\n"
                    "        b = {'db': {'port': 0}, 'flag': False}\n"
                    "        res = deep_merge(a, b)\n"
                    "        self.assertEqual(res, {'db': {'host': 'localhost', 'port': 0}, 'flag': False})\n"
                    "        self.assertEqual(a['db']['port'], 5432)\n"
                    "        self.assertTrue(a['flag'])\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
    ]
