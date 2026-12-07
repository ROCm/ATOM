# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Compare the ATOMesh and vLLM dumps of the DeepSeek-V4.1 parity corpus.

Render: exact token-id equality (or both sides refusing); on a mismatch the
first diverging index and the decoded context on both sides. The resolved
controls (thinking on/off and the effort budget, read from each prompt) and
the raw kwargs of both sides are reported beside it.

Parse: per router parser configuration, ATOMesh's non-streaming message and
every streamed schedule's assembled deltas against vLLM's non-streaming
message: content, reasoning_content, tool calls (names; arguments compared as
JSON values), finish_reason. vLLM's own streams are checked against its
non-streaming result too (self-consistency).

Usage: python3 compare.py --corpus c.json --atomesh a.json --vllm v.json
       --model-dir <ckpt> --out-dir <dir>
"""

import argparse
import collections
import json
import os
import re

CTX = 24


def load(path):
    with open(path) as f:
        return json.load(f)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def resolved_controls(prompt):
    if prompt is None:
        return None
    tail = prompt.rstrip()
    m = re.search(r"Reasoning Effort: (\d+) \(range", prompt)
    return {
        "thinking": tail.endswith("<｜Assistant｜><think>"),
        "chat_header": tail.endswith("<｜Assistant｜></think>"),
        "effort": int(m.group(1)) if m else None,
    }


def short_error(err):
    s = json.dumps(err, ensure_ascii=False)
    m = re.search(r'"message\\?":\s*\\?"([^"\\]*)', s)
    return (m.group(1) if m else s)[:240]


def compare_render(corpus, atom, vllm, tok):
    results = []
    for case in corpus["render_cases"]:
        cid = case["id"]
        a, v = atom["render"].get(cid), vllm["render"].get(cid)
        r = {"id": cid, "category": case["category"]}
        if a is None or v is None:
            r.update(status="missing")
        elif a["ok"] and v["ok"]:
            ai, vi = a["token_ids"], v["token_ids"]
            fast = a.get("token_ids_fastokens")
            if fast is not None:
                r["fastokens"] = "equal" if fast == ai else "differs"
            d = first_diff(ai, vi)
            vprompt = tok.decode(vi, skip_special_tokens=False)
            r["controls"] = {
                "atomesh": resolved_controls(a.get("prompt")),
                "vllm": resolved_controls(vprompt),
            }
            r["kwargs"] = {"atomesh": a.get("kwargs"), "vllm": v.get("kwargs")}
            r["n_tokens"] = {"atomesh": len(ai), "vllm": len(vi)}
            if v.get("structured_outputs") or a.get("tool_constraints"):
                r["constraint"] = {
                    "atomesh": a.get("tool_constraints"),
                    "vllm": v.get("structured_outputs"),
                }
            if d is None:
                r["status"] = "pass"
            else:
                lo = max(0, d - CTX)
                r.update(
                    status="token_mismatch",
                    first_diff=d,
                    context_atomesh=tok.decode(
                        ai[lo : d + CTX], skip_special_tokens=False
                    ),
                    context_vllm=tok.decode(
                        vi[lo : d + CTX], skip_special_tokens=False
                    ),
                    at_atomesh=tok.decode(ai[d : d + 6], skip_special_tokens=False),
                    at_vllm=tok.decode(vi[d : d + 6], skip_special_tokens=False),
                )
        elif not a["ok"] and not v["ok"]:
            r.update(
                status="both_reject",
                atomesh_error=short_error(a["error"]),
                vllm_error=short_error(v["error"]),
            )
        elif a["ok"]:
            vprompt = None
            r.update(
                status="vllm_rejects_atomesh_accepts",
                vllm_error=short_error(v["error"]),
                atomesh_controls=resolved_controls(a.get("prompt")),
                atomesh_kwargs=a.get("kwargs"),
            )
        else:
            r.update(
                status="atomesh_rejects_vllm_accepts",
                atomesh_error=short_error(a["error"]),
                vllm_controls=resolved_controls(
                    tok.decode(v["token_ids"], skip_special_tokens=False)
                ),
            )
        results.append(r)
    return results


def norm_args(raw):
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {"_unparsed": raw}


def norm_message(m):
    return {
        "content": m.get("content") or "",
        "reasoning_content": m.get("reasoning_content") or "",
        "tool_calls": [
            [tc.get("name"), norm_args(tc.get("arguments"))]
            for tc in m.get("tool_calls") or []
        ],
    }


def atom_nonstream_message(ns):
    msg = ns["message"]
    return {
        "content": msg.get("content"),
        "reasoning_content": msg.get("reasoning_content"),
        "tool_calls": [
            {
                "name": tc["function"]["name"],
                "arguments": tc["function"].get("arguments"),
            }
            for tc in msg.get("tool_calls") or []
        ],
    }


def diff_fields(ref, got):
    out = {}
    for k in ("content", "reasoning_content", "tool_calls", "finish_reason"):
        if ref.get(k) != got.get(k):
            out[k] = {"vllm": ref.get(k), "atomesh": got.get(k)}
    return out


def squash(text):
    return re.sub(r"\s+", "", text or "")


def whitespace_only(field_diffs):
    for k, d in field_diffs.items():
        if k not in ("content", "reasoning_content"):
            return False
        if squash(d["vllm"]) != squash(d["atomesh"]):
            return False
    return True


def compare_parse(corpus, atom, vllm):
    results = []
    vparse = vllm["parse"]
    for cfg in corpus["parser_configs"]:
        name = cfg["name"]
        aparse = atom["parse"][name]
        for case in corpus["parse_cases"]:
            cid = case["id"]
            a, v = aparse[cid], vparse[cid]
            r = {
                "config": name,
                "id": cid,
                "category": case["category"],
                "text": case["text"],
            }
            if "prepare_error" in a or "prepare_error" in v:
                if "prepare_error" in a and "prepare_error" in v:
                    r["status"] = "both_reject"
                else:
                    r["status"] = "reject_asymmetry"
                    r["atomesh_error"] = (
                        short_error(a.get("prepare_error"))
                        if "prepare_error" in a
                        else None
                    )
                    r["vllm_error"] = (
                        short_error(v.get("prepare_error"))
                        if "prepare_error" in v
                        else None
                    )
                results.append(r)
                continue
            if "error" in v["nonstream"] or "error" in a["nonstream"]:
                r["status"] = "error"
                r["errors"] = {
                    "vllm": v["nonstream"].get("error"),
                    "atomesh": a["nonstream"].get("error"),
                }
                results.append(r)
                continue
            ref = dict(
                norm_message(v["nonstream"]["message"]),
                finish_reason=v["nonstream"]["finish_reason"],
            )
            got = dict(
                norm_message(atom_nonstream_message(a["nonstream"])),
                finish_reason=a["nonstream"]["finish_reason"],
            )
            r["vllm"] = ref
            diffs = {}
            ns = diff_fields(ref, got)
            if ns:
                diffs["nonstream"] = ns
            for sched, s in a["stream"].items():
                sd = diff_fields(
                    ref, dict(norm_message(s), finish_reason=s.get("finish_reason"))
                )
                if s.get("errors"):
                    sd["errors"] = s["errors"]
                if sd:
                    diffs[f"stream:{sched}"] = sd
            vself = {}
            for sched, s in v["stream"].items():
                sd = diff_fields(
                    ref, dict(norm_message(s), finish_reason=s.get("finish_reason"))
                )
                if s.get("error"):
                    sd["error"] = s["error"]
                if sd:
                    vself[sched] = sd
            if vself:
                r["vllm_stream_self_diff"] = vself
            aself = {}
            for sched, s in a["stream"].items():
                sd = diff_fields(
                    got, dict(norm_message(s), finish_reason=s.get("finish_reason"))
                )
                if sd:
                    aself[sched] = {
                        k: {"nonstream": d["vllm"], "stream": d["atomesh"]}
                        for k, d in sd.items()
                    }
            if aself:
                # ATOMesh streaming disagrees with its own non-streaming parse.
                r["atomesh_stream_self_diff"] = aself
            if not diffs:
                r["status"] = "pass"
            elif all(whitespace_only(d) for d in diffs.values()):
                # Only leading/trailing/inner whitespace of content or
                # reasoning differs (tool calls and finish_reason agree).
                r["status"] = "mismatch_ws"
            else:
                r["status"] = "mismatch"
            if diffs:
                r["diffs"] = diffs
            results.append(r)
    return results


def summarize(render, parse):
    rs = collections.defaultdict(collections.Counter)
    for r in render:
        rs[r["category"]][r["status"]] += 1
    ctl = collections.Counter()
    for r in render:
        c = r.get("controls")
        if c:
            ctl["match" if c["atomesh"] == c["vllm"] else "differ"] += 1
    fast = collections.Counter(r["fastokens"] for r in render if "fastokens" in r)
    ps = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for r in parse:
        ps[r["config"]][r["category"]][r["status"]] += 1
    return {
        "render": {k: dict(v) for k, v in rs.items()},
        "render_controls": dict(ctl),
        "render_fastokens": dict(fast),
        "parse": {c: {k: dict(v) for k, v in d.items()} for c, d in ps.items()},
    }


def ok(statuses):
    return all(s in ("pass", "both_reject") for s in statuses)


def markdown(summary, render, parse, corpus):
    lines = ["# DSv4.1 gRPC parity: ATOMesh vs vLLM", ""]
    nr, npc = len(corpus["render_cases"]), len(corpus["parse_cases"])
    lines.append(
        f"Corpus: {nr} render cases, {npc} parse cases x {len(corpus['parser_configs'])} router parser configs."
    )
    lines.append("")
    lines.append("## Render (token ids)")
    lines.append("")
    lines.append("| category | result | statuses |")
    lines.append("|---|---|---|")
    for cat, st in sorted(summary["render"].items()):
        lines.append(f"| {cat} | {'PASS' if ok(st) else 'FAIL'} | {json.dumps(st)} |")
    lines.append("")
    lines.append(
        f"Resolved controls (thinking, effort budget) on cases both render: {summary['render_controls']}"
    )
    lines.append("")
    lines.append(
        "fastokens token ids vs the router's HuggingFace ids, on cases both render: "
        f"{summary.get('render_fastokens')}"
    )
    fast_bad = [r["id"] for r in render if r.get("fastokens") == "differs"]
    if fast_bad:
        lines.append(f"fastokens differs on: {', '.join(fast_bad)}")
    lines.append("")
    bad = [r for r in render if r["status"] not in ("pass", "both_reject")]
    if bad:
        lines.append("### Render mismatches")
        lines.append("")
        for r in bad:
            lines.append(f"- **{r['id']}** ({r['category']}): `{r['status']}`")
            if r["status"] == "token_mismatch":
                lines.append(
                    f"  - first diff at token {r['first_diff']} (n={r['n_tokens']}); controls {r['controls']}"
                )
                lines.append(f"  - atomesh: `{r['context_atomesh']!r}`")
                lines.append(f"  - vllm:    `{r['context_vllm']!r}`")
            else:
                for k in (
                    "atomesh_error",
                    "vllm_error",
                    "atomesh_controls",
                    "vllm_controls",
                ):
                    if r.get(k) is not None:
                        lines.append(f"  - {k}: `{r[k]}`")
        lines.append("")
    lines.append("## Parse (per router parser config)")
    lines.append("")
    for cfg, cats in summary["parse"].items():
        lines.append(f"### config `{cfg}`")
        lines.append("")
        lines.append("| category | result | statuses |")
        lines.append("|---|---|---|")
        for cat, st in sorted(cats.items()):
            lines.append(
                f"| {cat} | {'PASS' if ok(st) else 'FAIL'} | {json.dumps(st)} |"
            )
        lines.append("")
        for r in parse:
            if r["config"] != cfg or r["status"] in ("pass", "both_reject"):
                continue
            lines.append(f"- **{r['id']}** `{r['status']}`")
            if "diffs" in r:
                kinds = sorted({k for d in r["diffs"].values() for k in d})
                where = sorted(r["diffs"])
                first = r["diffs"][where[0]]
                lines.append(f"  - differs in {kinds} at {where}")
                for k, d in first.items():
                    lines.append(
                        f"  - {where[0]} {k}: vllm=`{json.dumps(d.get('vllm') if isinstance(d, dict) else d, ensure_ascii=False)[:200]}` atomesh=`{json.dumps(d.get('atomesh') if isinstance(d, dict) else None, ensure_ascii=False)[:200]}`"
                    )
            for k in ("atomesh_error", "vllm_error", "errors"):
                if r.get(k):
                    lines.append(
                        f"  - {k}: `{json.dumps(r[k], ensure_ascii=False)[:240]}`"
                    )
        lines.append("")
    lines.append("## ATOMesh streaming vs its own non-streaming")
    lines.append("")
    for r in parse:
        if r.get("atomesh_stream_self_diff"):
            d = r["atomesh_stream_self_diff"]
            lines.append(
                f"- [{r['config']}] {r['id']}: schedules {sorted(d)}; e.g. {json.dumps(d[min(d)], ensure_ascii=False)[:260]}"
            )
    lines.append("")
    vs = [
        r for r in parse if r.get("vllm_stream_self_diff") and r["config"] == "default"
    ]
    if vs:
        lines.append(
            "## vLLM streaming vs its own non-streaming (reference self-consistency)"
        )
        lines.append("")
        for r in vs:
            lines.append(
                f"- {r['id']}: {json.dumps(r['vllm_stream_self_diff'], ensure_ascii=False)[:300]}"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--atomesh", required=True)
    ap.add_argument("--vllm", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    corpus, atom, vllm = load(args.corpus), load(args.atomesh), load(args.vllm)
    render = compare_render(corpus, atom, vllm, tok)
    parse = compare_parse(corpus, atom, vllm)
    summary = summarize(render, parse)
    report = {"summary": summary, "render": render, "parse": parse}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out_dir, "report.md"), "w") as f:
        f.write(markdown(summary, render, parse, corpus))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
