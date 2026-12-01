"""Read-only IndicSQuAD alignment extraction for selected knowledge IDs."""
from __future__ import annotations

import json
import os
import urllib.request

LANGS = ("Hindi", "Bengali", "Tamil", "Telugu", "Kannada", "Marathi", "Gujarati")
CODES = {"Hindi": "hi", "Bengali": "bn", "Tamil": "ta", "Telugu": "te", "Kannada": "kn", "Marathi": "mr", "Gujarati": "gu"}


def main():
    with urllib.request.urlopen(os.environ["WANTED_URL"], timeout=120) as response:
        wanted = set(json.loads(response.read()))
    lang = os.environ["LANG_NAME"]
    code = CODES[lang]
    output = {}
    for split in ("train", "val"):
        path = f"/data/spark_cpt/rl_know_raw/indic-squad/{lang}/{split}.json"
        rows = json.load(open(path))
        for row in rows:
            item_id = f"indic_squad/{code}/{row['id']}"
            if item_id not in wanted:
                continue
            answers = [text.strip() for text in (row.get("answers") or {}).get("text", []) if text and text.strip()]
            if answers:
                output[item_id] = {"answers": sorted(set(answers)), "passage": row["context"]}
    missing = sorted(wanted - set(output))
    print(json.dumps({"lang": code, "aligned": len(output), "missing": len(missing), "missing_examples": missing[:10]}, ensure_ascii=False), flush=True)
    print("ALIGNMENT_JSON=" + json.dumps(output, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
