"""CPU tests for the RL data cleaning pass."""
import json
from pathlib import Path
import tempfile

from spark_cpt.rl_curate import MinHash, curate_items, difficulty_problem, tool_gold_problem, user_text
from spark_cpt.rl_extract import grams

END = "<｜end▁of▁sentence｜>"
START = "<｜start▁of▁sentence｜>"
PROBLEM = ("A train leaves the station at nine in the morning and travels at sixty kilometres per hour "
           "towards a city that is three hundred kilometres away. When does it arrive?")
SEARCH = {"type": "function", "function": {"name": "search", "parameters": {
    "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}}


def prompt(user):
    return f"{START}<|System|>Be brief.{END}{START}<|User|>{user}{END}{START}<|Bot|><think>"


def item(id_, user, pool="math", check="math", gold="5", **extra):
    return {"id": id_, "pool": pool, "lang": "en", "check": check, "gold": gold, "text": prompt(user), **extra}


def run(heldout, train, banned=(), policy=None, teacher=None):
    with tempfile.TemporaryDirectory() as tmp:
        report = curate_items((("heldout", heldout), ("train", train)), lambda it: it["text"], set(banned), tmp,
                              policy, teacher)
        kept = {split: [json.loads(l)["id"] for l in open(Path(tmp) / f"{split}.jsonl")]
                for split in ("heldout", "train")}
    return kept, report


def test_user_text_takes_only_user_turns():
    assert user_text(prompt("What is 2+2?")) == "What is 2+2?"


def test_tool_gold_must_match_its_schema():
    ok = {"tools": [SEARCH], "gold": [{"name": "search", "arguments": {"query": "x"}}]}
    assert tool_gold_problem(ok) is None
    assert tool_gold_problem({**ok, "gold": [{"name": "browse", "arguments": {}}]}) == "gold_tool_not_offered"
    assert tool_gold_problem({**ok, "gold": [{"name": "search", "arguments": {"limit": 3}}]}) == "gold_missing_required"
    assert tool_gold_problem({**ok, "gold": [{"name": "search", "arguments": {"query": "x", "page": 2}}]}) \
        == "gold_unknown_argument"


def test_minhash_finds_a_near_copy_only():
    index = MinHash()
    assert index.near("a", PROBLEM) is None
    assert index.near("b", PROBLEM.upper() + " Explain.") == "a"
    assert index.near("c", "Prove that there are infinitely many primes of the form four n plus three, "
                           "using a variant of the classical argument by Euclid.") is None


def test_difficulty_keeps_learnable_rows():
    policy = {"easy": (8, 8), "hard": (0, 8), "mid": (3, 8), "gold_ok": (0, 8)}
    teacher = {"gold_ok": (2, 8)}
    assert difficulty_problem({"id": "easy"}, policy, teacher) == "always_solved"
    assert difficulty_problem({"id": "hard"}, policy, teacher) == "never_solved"
    assert difficulty_problem({"id": "mid"}, policy, teacher) is None
    assert difficulty_problem({"id": "gold_ok"}, policy, teacher) is None
    assert difficulty_problem({"id": "unscored"}, policy, teacher) is None


def test_a_benchmark_gram_shared_by_many_rows_is_template_wording():
    template = "your entire response should be in english and all lowercase letters only please"
    leaked = "Natalia sold clips to forty eight of her friends in April and then she sold half as many clips in May"
    rows = [item(f"t{i}", f"{template} " + " ".join(f"w{i}x{k}" for k in range(30))) for i in range(50)]
    rows.append(item("leak", leaked + " How many clips did Natalia sell altogether this spring?"))
    banned = {hash(g) for g in grams(template)} | {hash(g) for g in grams(leaked)}
    kept, report = run([], rows, banned)
    assert kept["train"] == [f"t{i}" for i in range(50)], report
    assert report["dropped"]["train/math/contaminated"] == 1
    assert report["template_grams"]["ignored"] >= 1


def test_curate_drops_bad_golds_copies_and_contamination():
    bench = "Natalia sold clips to forty eight of her friends in April and then she sold half as many clips in May"
    heldout = [item("h1", PROBLEM)]
    train = [
        item("t1", PROBLEM + " Show your work."),
        item("t2", "Compute the sum of the first ten positive odd integers.", gold="2m-n=1"),
        item("t3", bench + " How many clips did she sell?"),
        item("t4", "Compute the sum of the first ten positive odd integers."),
        item("t5", "compute the sum of the first ten  positive odd integers."),
        item("t6", "Find the call.", pool="tools", check="tool_calls", tools=[SEARCH],
             gold=[{"name": "browse", "arguments": {}}]),
        item("h1", "Something else entirely, with enough words to be indexed by the near duplicate pass."),
        item("t7", "What is the smallest prime greater than one hundred?", gold="101"),
    ]
    kept, report = run(heldout, train, banned={hash(g) for g in grams(bench)}, policy={"t7": (8, 8)})
    assert kept == {"heldout": ["h1"], "train": ["t4"]}, report
    dropped = report["dropped"]
    assert dropped["train/math/near_duplicate"] == 1 and dropped["train/math/math_gold_uncheckable"] == 1
    assert dropped["train/math/contaminated"] == 1 and dropped["train/math/duplicate"] == 1
    assert dropped["train/tools/gold_tool_not_offered"] == 1 and dropped["train/math/same_id"] == 1
    assert dropped["train/math/always_solved"] == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)
