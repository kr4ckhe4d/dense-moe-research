"""Long prompts for the sparse-attention quality check (Qwen3.8-27B, 32K / 64K / 120K tokens).

Writes cache/longctx/prompts.json (token ids, for scripts/modal_longctx_sparse.py) and
experiments/results/longctx_sparse/prompts_manifest.json (the same without ids). Each item is a
shared context and its questions. Kinds:
  code         llama.cpp C++ source, the depth benchmark's corpus (benchmarks/depth_profile.py),
               + explain the last three functions / outline everything above
  prose        a PG19 test-set novel (Harold Frederic, The Lawton Girl, 1890)
               + summarize by chapter / what became of the first chapter's characters
  agent        a coding-agent session: tool calls that list, read and grep the transformers
               source, then a request to explain what was read and write a patch
  probe-code   the code corpus with RULER-style needles in comments: 8 keys with one 7-digit
               value each, one key with 4 values, one 5-step variable chain
  probe-prose  the same needles as paragraphs of the novel
Natural questions at 120K also get the per-layer sweep. Fixed seeds, so the output can be rebuilt.

    .venv/bin/python scripts/longctx_prompts.py
"""

from __future__ import annotations

import json
import random
import re
import string
from pathlib import Path

import pyarrow.parquet as pq
import transformers
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent.parent
TOK_DIR = HERE / "cache/hf/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
OUT = HERE / "cache/longctx/prompts.json"
MANIFEST = HERE / "experiments/results/longctx_sparse/prompts_manifest.json"
LENGTHS = [32000, 64000, 120000]
CODE_SRC = Path.home() / "llama.cpp-b12164-mmvq/src"  # a clean checkout of 4b77dee05
CODE_FILES = ["llama-model.cpp", "llama-context.cpp", "llama-graph.cpp", "llama-sampler.cpp"]
PG19 = HERE / "cache/longctx/pg19/test.parquet"  # emozilla/pg19-test
BOOK = "The Lawton Girl"
TF = Path(transformers.__file__).parent  # the agent session reads this source tree (5.20.2)

CODE_Q = {
    "explain": "Explain in detail what the last three functions in the code above do, including how they "
               "interact with the rest of the file and any edge cases they handle.",
    "outline": "Give an outline of all the code above: list its main structs, classes and functions in the "
               "order they appear, with one line on what each does.",
}
PROSE_Q = {
    "summary": "Summarize the story above chapter by chapter, one sentence per chapter.",
    "characters": "Which characters appear in the first chapter of the text above, and what has become of "
                  "each of them by the end of the text?",
}
PROBE_INTRO = ("Some special magic numbers and variable assignments are hidden inside the following text. "
               "Read it carefully; I will ask about them at the end.")


def render(tok, messages, tools=None) -> list[int]:
    ids = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, enable_thinking=False,
                                  tokenize=True)
    if not isinstance(ids, list):
        ids = ids["input_ids"]
    return list(ids)


def lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class Cutter:
    """Cuts a text at a line boundary to about n tokens."""

    def __init__(self, tok, text: str):
        self.text = text
        self.offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]

    def __call__(self, n: int) -> str:
        if n >= len(self.offsets):
            raise ValueError(f"corpus has only {len(self.offsets)} tokens, {n} asked")
        end = self.offsets[n][0]
        return self.text[:self.text.rfind("\n", 0, end) + 1]


def build(tok, item_id, kind, target, make_messages, questions, tools=None, budget_fn=None):
    """make_messages(n_tokens, question_text) -> messages with the corpus cut to about n_tokens.
    The cut is corrected until the longest prompt is within 0.5% under target."""
    n = target - 300
    for _ in range(8):
        full = [render(tok, make_messages(n, q["text"]), tools) for q in questions]
        longest = max(map(len, full))
        if target * 0.995 <= longest <= target:
            break
        n += int(target * 0.9975) - longest
    else:
        raise RuntimeError(f"{item_id}: could not hit {target} (last {longest})")
    alt = render(tok, make_messages(n, "Reply with OK."), tools)
    ctx = min([lcp(f, alt) for f in full] + [lcp(full[0], f) for f in full[1:]])
    item = {"id": item_id, "kind": kind, "target_len": target, "context_ids": full[0][:ctx], "questions": []}
    for q, f in zip(questions, full):
        item["questions"].append({**q, "suffix_ids": f[ctx:], "layer_sweep": q.get("layer_sweep", False)})
    return item


# ---------------------------------------------------------------- agent session

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read lines of a file in the repository; the output is line-numbered.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "grep", "description": "Search files under a path for a regular expression; prints path:line:text.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                       "required": ["pattern", "path"]}}},
    {"type": "function", "function": {
        "name": "list_dir", "description": "List a directory of the repository.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
]
AGENT_SYSTEM = ("You are a coding agent working in a checkout of the Hugging Face transformers repository "
                f"(version {transformers.__version__}). Use the tools to read code before you change it, and "
                "cite file paths and line numbers.")
AGENT_TASK = ("Assisted generation (speculative decoding) with Qwen3.5 models produces wrong tokens after a "
              "draft is rejected. Find out how the cache rolls back the Gated DeltaNet (linear-attention) "
              "layers after a rejection, and fix the bug.")
AGENT_FINAL = ("Stop reading files now. Based on what you have read, explain how a rejected draft is rolled "
               "back for the linear-attention layers, point to the responsible code with file paths and line "
               "numbers, and write the patch that fixes the problem.")


def _rel(p: Path) -> str:
    return "src/transformers/" + str(p.relative_to(TF))


def _read(path: Path, a: int, b: int) -> str:
    lines = path.read_text().splitlines()
    b = min(b, len(lines))
    return "\n".join(f"{i:6d}\t{lines[i - 1]}" for i in range(a, b + 1))


def _grep(pattern: str, path: Path, limit: int = 60) -> str:
    rx = re.compile(pattern)
    files = [path] if path.is_file() else sorted(path.rglob("*.py"))
    out = []
    for f in files:
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if rx.search(line):
                out.append(f"{_rel(f)}:{i}:{line.strip()[:200]}")
                if len(out) >= limit:
                    return "\n".join(out) + f"\n[stopped at {limit} matches]"
    return "\n".join(out) or "(no matches)"


def agent_steps() -> list[tuple[str, str, dict, str]]:
    """(assistant text, tool name, arguments, tool output) in session order."""
    steps = []
    qdir = TF / "models/qwen3_5"
    steps.append(("I'll start with the layout of the Qwen3.5 model directory.", "list_dir",
                  {"path": _rel(qdir)}, "\n".join(sorted(p.name for p in qdir.iterdir() if p.suffix == ".py"))))

    def read_all(path: Path, first: str, step: int = 450):
        n = len(path.read_text().splitlines())
        for k, a in enumerate(range(1, n + 1, step)):
            b = min(a + step - 1, n)
            text = first if k == 0 else f"Continuing with {path.name} from line {a}."
            steps.append((text, "read_file", {"path": _rel(path), "start_line": a, "end_line": b}, _read(path, a, b)))

    def grep(text, pattern, path):
        steps.append((text, "grep", {"pattern": pattern, "path": _rel(path)}, _grep(pattern, path)))

    read_all(qdir / "modeling_qwen3_5.py", "Let me read the Qwen3.5 modeling code, where the Gated DeltaNet layer lives.")
    grep("The DeltaNet layer reads `record_past` from its cache layer. Let me see where that is set.",
         r"record_past|activate_past_recording", TF)
    read_all(TF / "cache_utils.py", "Now the cache classes, to see how linear-attention states are stored and cropped.")
    grep("Where is `crop` called during generation?", r"\.crop\(|_crop_past_key_values", TF / "generation")
    read_all(TF / "generation/candidate_generator.py", "Reading the candidate generators used by assisted decoding.")
    u = TF / "generation/utils.py"
    lines = u.read_text().splitlines()
    start = next(i for i, l in enumerate(lines, 1) if "def _assisted_decoding" in l)
    grep("Let me find the assisted-decoding loop in generation/utils.py.", r"def _assisted_decoding|def _crop_past", u)
    for a in range(start, min(start + 900, len(lines)), 450):
        steps.append((f"Reading the assisted-decoding loop from line {a}.", "read_file",
                      {"path": _rel(u), "start_line": a, "end_line": a + 449}, _read(u, a, a + 449)))
    read_all(TF / "masking_utils.py", "The masks are built in masking_utils.py; reading it to check the offsets after a crop.")
    read_all(TF / "integrations/sdpa_attention.py", "And the SDPA attention wrapper.")
    read_all(TF / "models/qwen3_next/modeling_qwen3_next.py",
             "Qwen3-Next has the same hybrid layout; comparing its DeltaNet cache handling.")
    read_all(TF / "modeling_flash_attention_utils.py", "Finally the flash-attention helpers.")
    return steps


def agent_messages(steps, k: int, final: str) -> list[dict]:
    msgs = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": AGENT_TASK}]
    for text, name, args, output in steps[:k]:
        msgs.append({"role": "assistant", "content": text,
                     "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]})
        msgs.append({"role": "tool", "content": output})
    msgs.append({"role": "user", "content": final})
    return msgs


def build_agent(tok, target: int) -> dict:
    steps = agent_steps()
    lens = []
    for k in range(1, len(steps) + 1):
        lens.append(len(render(tok, agent_messages(steps, k, AGENT_FINAL), TOOLS)))
        if lens[-1] > target:
            break
    else:
        raise RuntimeError(f"agent session is only {lens[-1]} tokens")
    k = len(lens) - 1  # the most steps that fit
    full = render(tok, agent_messages(steps, k, AGENT_FINAL), TOOLS)
    alt = render(tok, agent_messages(steps, k, "Reply with OK."), TOOLS)
    ctx = lcp(full, alt)
    return {"id": f"agent-{target // 1000}k", "kind": "agent", "target_len": target, "context_ids": full[:ctx],
            "n_tool_calls": k, "questions": [{
                "qid": "patch", "qkind": "task", "text": AGENT_FINAL, "max_new": 256, "suffix_ids": full[ctx:],
                "layer_sweep": target == max(LENGTHS)}]}


# ---------------------------------------------------------------- probes

ADJ = ("silent amber brisk hollow crimson gentle rapid frozen golden hidden lucky quiet rusty scarlet sturdy "
       "tidy vivid wary young bold calm dusty eager fuzzy grand humble icy jolly keen lofty").split()
NOUN = ("harbor lantern falcon meadow compass glacier orchard beacon canyon violin pebble thistle quarry saddle "
        "walrus ember kettle marble otter prairie anchor bramble cobalt dune fjord gazebo hamlet island jasper "
        "kiln").split()


def make_needles(seed: int) -> dict:
    rng = random.Random(seed)
    keys = rng.sample([f"{a}-{n}" for a in ADJ for n in NOUN], 9)
    vals = rng.sample(range(10 ** 6, 10 ** 7), 12)
    names = []
    while len(names) < 5:
        s = "".join(rng.choice(string.ascii_uppercase) for _ in range(5))
        if s not in names:
            names.append(s)
    return {"single": [(keys[i], str(vals[i])) for i in range(8)], "mv_key": keys[8],
            "mv_vals": [str(v) for v in vals[8:12]], "vt_names": names, "vt_val": str(rng.randrange(10 ** 4, 10 ** 5)),
            "mv_depths": sorted(rng.uniform(0.05, 0.95) for _ in range(4)),
            "vt_depths": sorted(rng.uniform(0.05, 0.95) for _ in range(5))}


def needle_lines(nd: dict) -> list[tuple[float, str]]:
    out = [(0.05 + 0.12 * i, f"One of the special magic numbers for {k} is: {v}.") for i, (k, v) in enumerate(nd["single"])]
    out += [(d, f"One of the special magic numbers for {nd['mv_key']} is: {v}.") for d, v in zip(nd["mv_depths"], nd["mv_vals"])]
    names = nd["vt_names"]
    out += [(nd["vt_depths"][0], f"VAR {names[0]} = {nd['vt_val']}")]
    out += [(d, f"VAR {names[i + 1]} = VAR {names[i]}") for i, d in enumerate(nd["vt_depths"][1:])]
    return sorted(out)


def insert(text: str, needles: list[tuple[float, str]], code: bool) -> str:
    sep = "\n" if code else "\n\n"
    out, prev = [], 0
    for depth, line in needles:
        at = text.find(sep, int(depth * len(text)))
        at = len(text) if at < 0 else at + len(sep)
        at = max(at, prev)
        out.append(text[prev:at])
        out.append(f"// {line}\n" if code else f"{line}\n\n")
        prev = at
    out.append(text[prev:])
    return "".join(out)


def probe_questions(nd: dict, layer_sweep: bool = False) -> list[dict]:
    qs = [{"qid": f"niah{i}", "qkind": "niah", "max_new": 24, "expect": [v],
           "text": f"What is the special magic number for {k} mentioned in the provided text? Answer with the number only."}
          for i, (k, v) in enumerate(nd["single"])]
    qs.append({"qid": "mv", "qkind": "mv", "max_new": 64, "expect": nd["mv_vals"],
               "text": f"What are all the special magic numbers for {nd['mv_key']} mentioned in the provided text? "
                       "Answer with the numbers only, separated by commas."})
    qs.append({"qid": "vt", "qkind": "vt", "max_new": 64, "expect": nd["vt_names"],
               "text": f"Find all variables that are assigned the value {nd['vt_val']} in the text above, directly or "
                       "through a chain of other variables. Answer with the variable names only, separated by commas."})
    return qs


def main() -> None:
    tok = AutoTokenizer.from_pretrained(TOK_DIR)
    code = "".join((CODE_SRC / f).read_text() for f in CODE_FILES)
    book = pq.read_table(PG19).to_pandas()
    book = book[book.short_book_title.str.startswith(BOOK)].iloc[0]["text"]
    book = book[book.index("THE LAWTON GIRL"):]
    cut_code, cut_book = Cutter(tok, code), Cutter(tok, book)
    items = []
    for target in LENGTHS:
        big = target == max(LENGTHS)
        tag = f"{target // 1000}k"
        qs = [{"qid": k, "qkind": "task", "text": t, "max_new": 256, "layer_sweep": big} for k, t in CODE_Q.items()]
        items.append(build(tok, f"code-{tag}", "code", target,
                           lambda n, q: [{"role": "user", "content": f"```cpp\n{cut_code(n)}```\n\n{q}"}], qs))
        qs = [{"qid": k, "qkind": "task", "text": t, "max_new": 256, "layer_sweep": big} for k, t in PROSE_Q.items()]
        items.append(build(tok, f"prose-{tag}", "prose", target,
                           lambda n, q: [{"role": "user", "content": f"Here is the beginning of a novel.\n\n{cut_book(n)}\n\n{q}"}], qs))
        items.append(build_agent(tok, target))
        for kind, cut, code_like, seed in (("probe-code", cut_code, True, 11), ("probe-prose", cut_book, False, 12)):
            nd = make_needles(seed * 1000 + target)
            lines = needle_lines(nd)
            it = build(tok, f"{kind}-{tag}", kind, target,
                       lambda n, q, cut=cut, lines=lines, code_like=code_like: [{"role": "user", "content":
                           f"{PROBE_INTRO}\n\n{insert(cut(n - 420), lines, code_like)}\n\n{q}"}], probe_questions(nd))
            it["needles"] = lines
            items.append(it)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(items))
    man = []
    for it in items:
        m = {k: v for k, v in it.items() if k not in ("context_ids", "questions")}
        m["context_len"] = len(it["context_ids"])
        m["questions"] = [{k: v for k, v in q.items() if k != "suffix_ids"} | {"suffix_len": len(q["suffix_ids"])}
                          for q in it["questions"]]
        man.append(m)
        print(f"{it['id']:18s} context {m['context_len']:6d}  questions {len(it['questions'])}  longest "
              f"{m['context_len'] + max(len(q['suffix_ids']) for q in it['questions'])}")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(man, indent=1))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB), {sum(len(i['questions']) for i in items)} questions")


if __name__ == "__main__":
    main()
