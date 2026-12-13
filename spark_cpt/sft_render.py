"""Render SFT conversations with Spark's stock chat template and mark loss spans.

A conversation is off (no assistant turn carries reasoning) or thinking at low or high
effort. The template is the one that ships with the model, so a row is exactly what the
model sees at inference; low and high differ only in the template's ``thinking_effort``
system line, the one Spark's RL calibrated.

Effort comes from the existing traces, not from new data: a thinking conversation is
low when its longest trained reasoning is within the shortest ``--low-fraction`` of
its source and at most ``--low-max-think`` tokens. A cutoff per source keeps low from
meaning "an easy topic"; the cap keeps a short competition-math trace high.

- thinking: each assistant turn with reasoning is trained from after ``<think>``:
  the language line, the English reasoning, ``</think>``, the answer and the end
  token. The line names the target language (``target_language``: an explicit request
  such as "in Hindi" or "translate to Bengali" first, then the prompt's language); a
  prompt whose target differs from its own language gets the cross-lingual line
  ("The user asked in English, but requested the answer in Hindi. ..."). Assistant turns without reasoning stay as context (rendered ``</think>answer``
  by the template) with no loss, because the thinking generation prompt always opens
  ``<think>``.
- off: every assistant turn is trained from after ``</think>``. No reasoning, no
  language line and no effort line anywhere.

Most clients do not send reasoning back, so half of the multi-turn conversations (by id
hash) drop the reasoning of assistant turns before the latest user message; those turns
become context. Reasoning inside the latest exchange, tool-call loops included, stays.

A thinking conversation in which some assistant reply carries no reasoning would never
train that reply. In translated tool dialogues that is every Indic answer after a tool
result (only the English-reasoned tool calls carry a trace). A fixed share of such
conversations (``--off-share``, by id hash, independent of the history choice) is
rendered off instead, all reasoning removed, so every call and every reply is trained;
the rest stay thinking and train the reasoned calls. Only for ``--off-sources``, whose
unreasoned replies come from the same named teacher; elsewhere (general2) they can be
older chat history of unknown origin and stay context.

Every special token comes from the template. A record whose text contains any added
token string (``<think>``, ``</think>``, ``<|User|>``, ``<tool_call>``...) is dropped, so
data text can never forge a boundary. A record whose assistant claims to be another
lab's model is dropped too (``identity_filter``), as is one whose trained reply is written
in a script its target language does not use (an untranslated English answer under a
Hindi prompt, a translation with no request to translate). Spans are checked against the tokenization of
the whole row: each trained span must start and end on a token boundary and the
rendered prefix of every trained turn must equal the template's generation prompt.
Overlong rows are dropped, never truncated.

Output rows: {id, lang, source, mode (off/low/high), ids, loss_spans, think_tokens, answer_tokens};
``loss_spans`` are [start, end) token positions whose tokens carry loss.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from spark_cpt.identity_filter import identity_hit
from spark_cpt.target_language import (NAMES as LANG_NAMES, answer_consistent, explicit_target, language_line,
                                       last_user, target_language)

EFFORTS = ("low", "high")
TOOL_PROMPT = re.compile(r"# Tools\n\nYou may call one or more functions.*?<tools>.*?</tools>.*?"
                         r"<tool_call>\n\{\"name\": <function-name>, \"arguments\": <args-json-object>\}\n</tool_call>",
                         re.S)


class Renderer:
    def __init__(self, template_path, tokenizer_path, max_tokens):
        from tokenizers import Tokenizer
        from transformers.utils.chat_template_utils import _compile_jinja_template

        self.template = _compile_jinja_template(Path(template_path).read_text())
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        spec = json.loads(Path(tokenizer_path).read_text())
        self.specials = sorted({item["content"] for item in spec["added_tokens"]}, key=len, reverse=True)
        self.max_tokens = max_tokens
        self.think_close = self.tokenizer.token_to_id("</think>")

    def text(self, messages, tools, thinking, generation, effort=None):
        extra = {"reasoning_effort": effort} if thinking and effort else {}
        return self.template.render(messages=messages, tools=tools or None, enable_thinking=thinking,
                                    add_generation_prompt=generation, raise_exception=_raise, **extra)

    def think_length(self, messages):
        """Tokens in the longest assistant reasoning (0: an off conversation)."""
        return max((len(self.tokenizer.encode(m["reasoning_content"].strip(), add_special_tokens=False).ids)
                    for m in messages if m["role"] == "assistant" and (m.get("reasoning_content") or "").strip()),
                   default=0)

    def forged(self, value):
        if isinstance(value, str):
            return any(token in value for token in self.specials)
        if isinstance(value, dict):
            return any(self.forged(v) for v in value.values())
        if isinstance(value, list):
            return any(self.forged(v) for v in value)
        return False

    def languages(self, messages, lang, input_lang):
        """Input and answer language. ``input_lang`` marks Latin-script Indic as that language."""
        source, target = target_language(messages, lang)
        if not input_lang:
            return source, target
        user = last_user(messages)
        explicit = explicit_target(user if isinstance(user, str) else "")
        if explicit is None:
            for message in messages:
                if message["role"] == "system" and isinstance(message.get("content"), str):
                    explicit = explicit_target(message["content"]) or explicit
        return input_lang, explicit or input_lang

    def render(self, messages, lang, tools=None, effort="high", input_lang=None, *, fast=False):
        """(row, None) or (None, drop reason). ``effort`` applies only if the conversation thinks."""
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {EFFORTS}")
        if lang not in LANG_NAMES:
            return None, "unknown_language"
        if self.forged(messages) or self.forged(tools):
            return None, "special_token_in_text"
        if identity_hit(messages, lang):
            return None, "foreign_identity"
        messages = [dict(m) for m in messages]
        for m in messages:
            for call in m.get("tool_calls") or []:
                args = call.get("function", {}).get("arguments")
                if isinstance(args, str):
                    try:
                        call["function"]["arguments"] = json.loads(args)
                    except json.JSONDecodeError:
                        return None, "bad_tool_arguments"
                if not isinstance(call["function"].get("arguments"), dict):
                    return None, "bad_tool_arguments"
        thinking = any(m["role"] == "assistant" and (m.get("reasoning_content") or "").strip() for m in messages)
        trained = []
        for k, m in enumerate(messages):
            if m["role"] != "assistant":
                continue
            reasoning = (m.get("reasoning_content") or "").strip()
            if not reasoning and not (m.get("content") or "").strip() and not m.get("tool_calls"):
                return None, "empty_assistant_turn"
            if not thinking or reasoning:
                source, target = self.languages(messages[:k], lang, input_lang)
                if not answer_consistent(m.get("content") or "", target):
                    return None, "answer_not_in_target_language"
            if thinking and reasoning:
                m["reasoning_content"] = language_line(source, target) + reasoning
                trained.append(k)
            elif not thinking:
                m.pop("reasoning_content", None)
                trained.append(k)
            else:
                m.pop("reasoning_content", None)
        if not trained:
            return None, "no_trained_turn"
        opener = "<think>" if thinking else "</think>"
        spans_chars = []
        try:
            full = self.text(messages, tools, thinking, False, effort)
            for k in ([] if fast else trained):
                prefix = self.text(messages[:k], tools, thinking, True, effort)
                upto = self.text(messages[:k + 1], tools, thinking, False, effort)
                if not prefix.endswith(opener) or not upto.startswith(prefix) or not full.startswith(upto):
                    return None, "template_prefix_mismatch"
                spans_chars.append((len(prefix), len(upto)))
        except Exception:
            return None, "template_error"
        encoding = self.tokenizer.encode(full, add_special_tokens=False)
        ids, offsets = encoding.ids, encoding.offsets
        if len(ids) > self.max_tokens:
            return None, "too_long"
        starts, ends = {}, {}
        for i, (start, end) in enumerate(offsets):
            starts.setdefault(start, i)
            ends[end] = i + 1
        spans = []
        if fast:
            # Raw message/tool strings cannot contain added-token strings
            # (forged() above). These markers therefore come only from the
            # unmodified stock template, including every assistant EOS.
            bot=self.tokenizer.token_to_id('<|Bot|>')
            think=self.tokenizer.token_to_id('<think>')
            assistant_turns=[k for k,m in enumerate(messages) if m['role']=='assistant']
            markers=[i for i,t in enumerate(ids) if t==bot]
            if bot is None or think is None or len(markers)!=len(assistant_turns):
                return None,'unsupported_fast_assistant_markers'
            trained_set=set(trained)
            for position,k in zip(markers,assistant_turns):
                expected=think if thinking and messages[k].get('reasoning_content') else self.think_close
                if position<1 or ids[position-1]!=0 or position+1>=len(ids) or ids[position+1]!=expected:
                    return None,'fast_assistant_prefix_mismatch'
                if k in trained_set:
                    try:end=ids.index(1,position+2)+1
                    except ValueError:return None,'missing_assistant_eos'
                    spans.append([position+2,end])
        else:
            for lo, hi in spans_chars:
                if lo not in starts or hi not in ends:
                    return None, "span_not_on_token_boundary"
                spans.append([starts[lo], ends[hi]])
        if ids[0] != 0 or ids[-1] != 1:
            return None, "row_not_bos_to_eod"
        think_tokens = answer_tokens = 0
        for lo, hi in spans:
            cut = ids.index(self.think_close, lo, hi) + 1 if thinking else lo
            think_tokens += cut - lo
            answer_tokens += hi - cut
        return {"mode": effort if thinking else "off", "ids": ids, "loss_spans": spans,
                "think_tokens": think_tokens, "answer_tokens": answer_tokens}, None


def _raise(message):
    raise ValueError(message)


def bodhan_messages(record):
    """Template messages from a translated I5 record: Indic text, English reasoning."""
    messages = []
    for turn in record["turns"]:
        # The template has no developer role; OpenAI-style developer instructions are system turns.
        role = "system" if turn["role"] == "developer" else turn["role"]
        m = {"role": role, "content": turn.get("content") or ""}
        reasoning = turn.get("think") or turn.get("reasoning_content")
        if turn["role"] == "assistant" and reasoning:
            m["reasoning_content"] = reasoning
        if turn.get("tool_calls"):
            m["tool_calls"] = json.loads(json.dumps(turn["tool_calls"]))
        messages.append(m)
    return messages


def without_tool_prompt(messages, tools):
    """Drop a Hermes/Qwen tool block copied into a system turn (Toucan); the template renders ``tools``."""
    if not tools:
        return messages
    kept = []
    for m in messages:
        if m["role"] == "system":
            rest = TOOL_PROMPT.sub("", m.get("content") or "").strip()
            if rest != (m.get("content") or "").strip():
                if rest:
                    kept.append(dict(m, content=rest))
                continue
        kept.append(m)
    return kept


def without_history_reasoning(messages):
    """Earlier exchanges as clients send them back: answers and tool calls, no reasoning."""
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    return [{k: v for k, v in m.items() if k != "reasoning_content"} if i < last_user and m["role"] == "assistant"
            else m for i, m in enumerate(messages)]


def drops_history_reasoning(record_id):
    return int(hashlib.sha256(record_id.encode()).hexdigest()[:8], 16) % 2 == 1


def starves_replies(messages):
    """True if the conversation thinks and some assistant reply has no reasoning (context only)."""
    assistant = [m for m in messages if m["role"] == "assistant"]
    reasoned = [bool((m.get("reasoning_content") or "").strip()) for m in assistant]
    return any(reasoned) and any(not r and (m.get("content") or "").strip() for m, r in zip(assistant, reasoned))


def renders_off(record_id, share):
    return int(hashlib.sha256(("off:" + record_id).encode()).hexdigest()[:8], 16) < share * 2 ** 32


def without_reasoning(messages):
    return [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]


def effort_cutoffs(lengths_by_source, low_fraction, low_max_think):
    """Per source, the longest reasoning still rendered low (0: the source has no low rows)."""
    cutoffs = {}
    for source, lengths in lengths_by_source.items():
        lengths = sorted(lengths)
        k = int(low_fraction * len(lengths))
        cutoffs[source] = min(lengths[k - 1], low_max_think) if k else 0
    return cutoffs


def effort_for(think_length, cutoff):
    return "low" if 0 < think_length <= cutoff else "high"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inputs", nargs="+", help="accepted.jsonl files of translated I5 records")
    parser.add_argument("--template", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--out", help="rendered rows (JSONL); omit to only count")
    parser.add_argument("--drop-sources", default="general,knowledge,tooluse",
                        help="sources dropped at assembly (held general, undisclosed UltraData teachers)")
    parser.add_argument("--low-fraction", type=float, default=0.35,
                        help="share of each source's thinking conversations eligible for low effort")
    parser.add_argument("--low-max-think", type=int, default=4096,
                        help="a conversation whose longest reasoning exceeds this is always high")
    parser.add_argument("--off-share", type=float, default=0.5,
                        help="share of thinking conversations with unreasoned replies rendered off")
    parser.add_argument("--off-sources", default="agentcs,agentsearch,agentv4",
                        help="sources whose unreasoned replies come from the same named teacher as the "
                        "reasoned turns (general2's unreasoned turns are older chat history and stay context)")
    args = parser.parse_args()
    renderer = Renderer(args.template, args.tokenizer, args.max_tokens)
    dropped_sources = set(filter(None, args.drop_sources.split(",")))
    off_sources = set(filter(None, args.off_sources.split(",")))
    stats = Counter()

    def conversations(count):
        for path in args.inputs:
            for line in open(path):
                if not line.strip():
                    continue
                record = json.loads(line)
                source = record.get("source", "")
                if source in dropped_sources:
                    stats[f"drop:{source}:source_not_used"] += count
                    continue
                if identity_hit(record["turns"], record["lang"]):
                    stats[f"drop:{source}:foreign_identity"] += count
                    continue
                messages = without_tool_prompt(bodhan_messages(record), record.get("tools"))
                if source in off_sources and starves_replies(messages) and renders_off(record["id"], args.off_share):
                    stats[f"off_for_replies:{source}"] += count
                    yield record, source, without_reasoning(messages)
                    continue
                if drops_history_reasoning(record["id"]):
                    stripped = without_history_reasoning(messages)
                    if stripped != messages:
                        stats[f"history_reasoning_dropped:{source}"] += count
                    messages = stripped
                yield record, source, messages

    lengths = {}
    for _, source, messages in conversations(0):
        length = renderer.think_length(messages)
        if length:
            lengths.setdefault(source, []).append(length)
    cutoffs = effort_cutoffs(lengths, args.low_fraction, args.low_max_think)
    stats.update({f"low_cutoff:{source}": cutoff for source, cutoff in cutoffs.items()})
    out = open(args.out, "w") if args.out else None
    for record, source, messages in conversations(1):
        effort = effort_for(renderer.think_length(messages), cutoffs.get(source, 0))
        row, reason = renderer.render(messages, record["lang"], record.get("tools"), effort,
                                      record.get("input_lang"))
        if reason:
            stats[f"drop:{source}:{reason}"] += 1
            continue
        mode = row["mode"]
        stats[f"keep:{source}:{mode}"] += 1
        stats[f"tokens:{mode}"] += len(row["ids"])
        stats[f"loss:{mode}:think"] += row["think_tokens"]
        stats[f"loss:{mode}:answer"] += row["answer_tokens"]
        stats[f"tokens_by_source:{source}:{mode}"] += len(row["ids"])
        if out:
            out.write(json.dumps({"id": record["id"], "lang": record["lang"], "source": source} | row) + "\n")
    if out:
        out.close()
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    main()
