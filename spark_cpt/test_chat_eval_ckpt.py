"""Per-item eval checkpoint load/append, no GPU."""
import json
from pathlib import Path

from spark_cpt.chat_eval import CKPT, ckpt_append, ckpt_load


def test_ckpt_roundtrip(tmp_path: Path):
    CKPT.update(dir=tmp_path, name="m", task="gsm8k_think")
    ckpt_append({"i": "en:0", "correct": True, "finished": True})
    ckpt_append({"i": "en:1", "correct": False, "finished": True})
    items = ckpt_load()
    assert [x["i"] for x in items] == ["en:0", "en:1"]
    assert items[0]["correct"] is True
    text = (tmp_path / "m.gsm8k_think.jsonl").read_text()
    assert json.loads(text.splitlines()[1])["i"] == "en:1"


if __name__ == "__main__":
    import tempfile
    test_ckpt_roundtrip(Path(tempfile.mkdtemp()))
    print("ok   test_ckpt_roundtrip")
