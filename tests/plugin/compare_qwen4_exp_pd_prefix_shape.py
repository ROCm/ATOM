# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Compare recorded split-cold and warm forwards; refuse unmatched shapes."""

import argparse
import json
from pathlib import Path


def shape_signature(event):
    """Physical slots and request IDs differ; ordered token content must not."""
    return (
        tuple(event["input_shape"]),
        tuple(event["query_start_loc"]),
        tuple(
            (row["prefix"], row["extend"], row["query_sha256"]) for row in event["rows"]
        ),
    )


def find_event(report, rid, rank, *, prefix=None, end=None):
    matches = []
    for event in report["events"]:
        if event["rank"] != rank:
            continue
        for row_index, row in enumerate(event["rows"]):
            if row["rid"] != rid:
                continue
            if prefix is not None and row["prefix"] != prefix:
                continue
            if end is not None and row["prefix"] + row["extend"] != end:
                continue
            matches.append((event, row_index))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one trace for {rid}, rank={rank}, prefix={prefix}, end={end}; got {len(matches)}"
        )
    return matches[0]


def output_gap(first, second):
    a = first["response"]["meta_info"]["output_token_logprobs"]
    b = second["response"]["meta_info"]["output_token_logprobs"]
    if not a or [v[1] for v in a] != [v[1] for v in b]:
        return None
    return max(abs(x[0] - y[0]) for x, y in zip(a, b))


def load_tensors(report, event):
    import torch

    return torch.load(
        Path(report["probe_dir"]) / event["tensor_file"],
        map_location="cpu",
        weights_only=True,
    )


def state_differences(first, second):
    import torch

    if first.keys() != second.keys():
        raise ValueError("State buffer sets differ")
    rows = {}
    for key in first:
        a, b = first[key], second[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"State layout differs for {key}")
        same = torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
        diff = a.float() - b.float()
        rows[key] = {
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "same_bytes": same,
            "max_abs": float(diff.abs().max()),
            "rmse": float(diff.square().mean().sqrt()),
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-cold", type=Path, required=True)
    parser.add_argument("--warm", type=Path, required=True)
    parser.add_argument(
        "--full-cold", type=Path, help="Optional unchunked cold diagnostics"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logprob-tolerance", type=float, default=0.06)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    cold = json.loads(args.split_cold.read_text())
    warm = json.loads(args.warm.read_text())
    full = json.loads(args.full_cold.read_text()) if args.full_cold else None
    if cold["arm"] != "split_cold" or warm["arm"] != "warm":
        raise ValueError("Expected split_cold and warm reports")
    for role in ("prefill", "decode"):
        for key in (
            "tp_size",
            "ep_size",
            "page_size",
            "speculative_num_steps",
            "speculative_num_draft_tokens",
        ):
            if cold["servers"][role][key] != warm["servers"][role][key]:
                raise ValueError(f"Control configurations differ: {role}.{key}")
    summary = {
        "split_cold": str(args.split_cold),
        "warm": str(args.warm),
        "full_cold": str(args.full_cold) if args.full_cold else None,
        "scope": "Observed P forward shapes are matched. Later D forward shapes are not constrained.",
        "comparisons": [],
    }
    cases = [sample for sample in warm["samples"] if sample["label"].endswith("_code")]
    controls = [
        sample for sample in cold["samples"] if sample["label"].endswith("_code")
    ]
    boundary = 4992
    ranks = range(int(cold["servers"]["prefill"]["tp_size"]))
    for case in cases:
        warm_event, _ = find_event(warm, case["rid"], 0, prefix=boundary)
        same_mode = "_mixed_" if "_mixed_" in case["label"] else "_serial_"
        matched = []
        for control in controls:
            if (
                same_mode not in control["label"]
                or control["input_ids"] != case["input_ids"]
            ):
                continue
            if all(
                shape_signature(
                    find_event(cold, control["rid"], rank, prefix=boundary)[0]
                )
                == shape_signature(
                    find_event(warm, case["rid"], rank, prefix=boundary)[0]
                )
                for rank in ranks
            ):
                matched.append(control)
        item = {
            "label": case["label"],
            "shape_matched_controls": len(matched),
            "shape": shape_signature(warm_event),
        }
        if len(matched) < 2:
            item.update(
                passed=False,
                error="Fewer than two controls with identical ordered forward shapes/content",
            )
            summary["comparisons"].append(item)
            continue
        gaps = [output_gap(case, control) for control in matched]
        spreads = [output_gap(a, b) for a in matched for b in matched]
        if None in gaps or None in spreads:
            item.update(passed=False, error="Output token IDs differ")
            summary["comparisons"].append(item)
            continue
        bound = max(args.logprob_tolerance, 2 * max(spreads))
        item.update(
            max_output_logprob_gap=max(gaps),
            cold_output_logprob_spread=max(spreads),
            logprob_bound=bound,
        )
        item["same_text"] = all(
            case["response"]["text"] == c["response"]["text"] for c in matched
        )
        item["warm_cached_tokens"] = case["response"]["meta_info"].get("cached_tokens")
        item["control_cached_tokens"] = [
            c["response"]["meta_info"].get("cached_tokens") for c in matched
        ]
        item["state_comparisons"] = {}
        first_gaps = []
        probe_api_gaps = []
        for rank in ranks:
            event, row = find_event(warm, case["rid"], rank, prefix=boundary)
            current = load_tensors(warm, event)
            seed_rid = case["rid"].rsplit("_", 1)[0] + "_seed"
            seed_event, _ = find_event(warm, seed_rid, rank, prefix=0)
            seed = load_tensors(warm, seed_event)
            restored = state_differences(
                seed[f"checkpoint:{seed_rid}"], current[f"before:{case['rid']}"]
            )
            control = matched[0]
            reference_event, ref_row = find_event(
                cold, control["rid"], rank, prefix=boundary
            )
            reference = load_tensors(cold, reference_event)
            prefix_event, _ = find_event(cold, control["rid"], rank, end=boundary)
            prefix = load_tensors(cold, prefix_event)
            continued = state_differences(
                prefix[f"after:{control['rid']}"], reference[f"before:{control['rid']}"]
            )
            cross = state_differences(
                reference[f"before:{control['rid']}"], current[f"before:{case['rid']}"]
            )
            item["state_comparisons"][str(rank)] = {
                "warm_checkpoint_restore_exact": all(
                    x["same_bytes"] for x in restored.values()
                ),
                "cold_chunk_continuation_exact": all(
                    x["same_bytes"] for x in continued.values()
                ),
                "normal_vs_cached_prefix": cross,
                "cold_controls_continue_exactly": {},
            }
            # P's first output isolates prefill; later D batch shapes are not constrained.
            token = case["response"]["meta_info"]["output_token_logprobs"][0][1]
            actual_logprob = (
                current["next_token_logits"][row].float().log_softmax(-1)[token]
            )
            probe_api_gaps.append(
                abs(
                    float(actual_logprob)
                    - case["response"]["meta_info"]["output_token_logprobs"][0][0]
                )
            )
            for control in matched:
                ref_event, ref_row = find_event(
                    cold, control["rid"], rank, prefix=boundary
                )
                ref = load_tensors(cold, ref_event)
                ref_prefix_event, _ = find_event(
                    cold, control["rid"], rank, end=boundary
                )
                ref_prefix = load_tensors(cold, ref_prefix_event)
                ref_continuation = state_differences(
                    ref_prefix[f"after:{control['rid']}"],
                    ref[f"before:{control['rid']}"],
                )
                item["state_comparisons"][str(rank)]["cold_controls_continue_exactly"][
                    control["rid"]
                ] = all(value["same_bytes"] for value in ref_continuation.values())
                ref_logprob = (
                    ref["next_token_logits"][ref_row].float().log_softmax(-1)[token]
                )
                first_gaps.append(float((actual_logprob - ref_logprob).abs()))
                probe_api_gaps.append(
                    abs(
                        float(ref_logprob)
                        - control["response"]["meta_info"]["output_token_logprobs"][0][
                            0
                        ]
                    )
                )
        item["max_prefill_first_token_logprob_gap"] = max(first_gaps)
        item["prefill_logprob_bound"] = args.logprob_tolerance
        item["max_probe_to_api_logprob_gap"] = max(probe_api_gaps)
        if full is not None:
            full_controls = [
                sample
                for sample in full["samples"]
                if same_mode in sample["label"]
                and sample["label"].endswith("_code")
                and sample["input_ids"] == case["input_ids"]
            ]
            item["full_cold_diagnostic"] = {
                "controls": len(full_controls),
                "first_token_logprob_gaps": [
                    abs(
                        case["response"]["meta_info"]["output_token_logprobs"][0][0]
                        - sample["response"]["meta_info"]["output_token_logprobs"][0][0]
                    )
                    for sample in full_controls
                ],
                "all_output_logprob_gaps": [
                    output_gap(case, sample) for sample in full_controls
                ],
            }
        item["passed"] = (
            item["same_text"]
            and max(gaps) <= bound
            and max(first_gaps) <= args.logprob_tolerance
            and max(probe_api_gaps) <= 1e-4
            and item["warm_cached_tokens"] == boundary
            and all(value == 0 for value in item["control_cached_tokens"])
            and all(
                x["warm_checkpoint_restore_exact"]
                and x["cold_chunk_continuation_exact"]
                and all(x["cold_controls_continue_exactly"].values())
                for x in item["state_comparisons"].values()
            )
        )
        summary["comparisons"].append(item)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n")
        print(
            item["label"],
            "passed=",
            item["passed"],
            "first-token-gap=",
            max(first_gaps),
            "all-output-gap=",
            max(gaps),
            flush=True,
        )
    summary["passed"] = bool(cases) and all(
        item["passed"] for item in summary["comparisons"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print("PASS" if summary["passed"] else "FAIL", args.output)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
