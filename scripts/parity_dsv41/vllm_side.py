# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""vLLM side of the DeepSeek-V4.1 parity harness.

Drives vLLM's own GPU-less render server (`vllm launch render`, started by
`vllm_render_server.py` with the serving recipe's flags) over HTTP:
- render: POST /v1/chat/completions/render (OnlineRenderer.render_chat, the
  preprocessing `vllm serve` runs: build_chat_params -> DeepseekV41Renderer ->
  DeepseekV41Tokenizer.apply_chat_template -> encode);
- parse: POST /v1/chat/completions/derender, non-streaming (one
  `parser.parse` over the whole output, as the chat full generator does) and
  streaming (one call per engine chunk, state carried, `parse_delta` per chunk
  through ChatStreamProcessor, as the chat stream generator does).

Usage: python3 vllm_side.py --corpus corpus.json --out vllm.json [--url http://127.0.0.1:18100]
"""

import argparse
import json
import urllib.error
import urllib.request


def post(url, path, body):
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        url + path, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(text)
        except ValueError:
            return e.code, {"raw": text}


def render(url, body):
    status, out = post(url, "/v1/chat/completions/render", body)
    if status != 200 or "token_ids" not in out:
        return {"ok": False, "error": {"status": status, "body": out}}
    sp = out.get("sampling_params") or {}
    return {
        "ok": True,
        "token_ids": out["token_ids"],
        "kwargs": (out.get("reasoning_parser_kwargs") or {}).get(
            "chat_template_kwargs"
        ),
        "parse_context": out.get("parse_context"),
        "reasoning_ended": out.get("reasoning_ended"),
        "structured_outputs": sp.get("structured_outputs"),
        "skip_special_tokens": sp.get("skip_special_tokens"),
        "stop": sp.get("stop"),
        "stop_token_ids": sp.get("stop_token_ids"),
    }


def message_of(choice):
    msg = choice.get("message") or {}
    return {
        "content": msg.get("content"),
        "reasoning_content": msg.get("reasoning_content", msg.get("reasoning")),
        "tool_calls": [
            {
                "id": tc.get("id"),
                "name": tc["function"]["name"],
                "arguments": tc["function"].get("arguments"),
            }
            for tc in msg.get("tool_calls") or []
        ],
    }


def assemble(chunks):
    content, reasoning, saw_c, saw_r = "", "", False, False
    calls, finish = {}, None
    for chunk in chunks:
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content") is not None:
                saw_c = True
                content += delta["content"]
            r = delta.get("reasoning_content", delta.get("reasoning"))
            if r is not None:
                saw_r = True
                reasoning += r
            for tc in delta.get("tool_calls") or []:
                entry = calls.setdefault(tc.get("index", 0), {})
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["name"] = entry.get("name", "") + fn["name"]
                if fn.get("arguments") is not None:
                    entry["arguments"] = entry.get("arguments", "") + fn["arguments"]
            if choice.get("finish_reason") is not None:
                finish = choice["finish_reason"]
    return {
        "content": content if saw_c else None,
        "reasoning_content": reasoning if saw_r else None,
        "tool_calls": [dict(v, index=k) for k, v in sorted(calls.items())],
        "finish_reason": finish,
        "n_chunks": len(chunks),
    }


def parse_case(url, case, prompt_ids):
    ids, finish = case["output_ids"], case.get("finish_reason", "stop")
    out = {}
    status, resp = post(
        url,
        "/v1/chat/completions/derender",
        {
            "stream": False,
            "generate_response": {
                "choices": [{"index": 0, "finish_reason": finish, "token_ids": ids}],
                "prompt_token_ids": prompt_ids,
            },
            "prompt_token_ids": prompt_ids,
            "chat_request": case["request"],
        },
    )
    if status != 200:
        out["nonstream"] = {"error": resp, "status": status}
    else:
        choice = resp["choices"][0]
        out["nonstream"] = {
            "message": message_of(choice),
            "finish_reason": choice.get("finish_reason"),
        }
    streams = {}
    stream_request = dict(case["request"], stream=True)
    for name, sizes in case["schedules"].items():
        state, chunks, at, error = None, [], 0, None
        for i, size in enumerate(sizes):
            last = i == len(sizes) - 1
            piece = ids[at : at + size]
            at += size
            body = {
                "stream": True,
                "generate_chunk": {
                    "choices": [
                        {
                            "index": 0,
                            "token_ids": piece,
                            "finish_reason": finish if last else None,
                        }
                    ],
                },
                "stream_state": state,
                "prompt_token_ids": prompt_ids,
                "chat_request": stream_request,
            }
            status, resp = post(url, "/v1/chat/completions/derender", body)
            if status != 200:
                error = {"status": status, "body": resp, "chunk": i}
                break
            chunks.append(resp["chunk"])
            state = resp["stream_state"]
        streams[name] = assemble(chunks)
        if error:
            streams[name]["error"] = error
    out["stream"] = streams
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:18100")
    args = ap.parse_args()
    with open(args.corpus) as f:
        corpus = json.load(f)
    out = {"side": "vllm", "render": {}, "parse": {}}
    for case in corpus["render_cases"]:
        out["render"][case["id"]] = render(args.url, case["request"])
    for case in corpus["parse_cases"]:
        r = render(args.url, case["request"])
        if not r["ok"]:
            out["parse"][case["id"]] = {"prepare_error": r["error"]}
            continue
        entry = parse_case(args.url, case, r["token_ids"])
        entry["render"] = {
            k: r[k]
            for k in (
                "kwargs",
                "reasoning_ended",
                "structured_outputs",
                "skip_special_tokens",
            )
        }
        out["parse"][case["id"]] = entry
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(
        f"vllm side: {len(out['render'])} render, {len(out['parse'])} parse -> {args.out}"
    )


if __name__ == "__main__":
    main()
