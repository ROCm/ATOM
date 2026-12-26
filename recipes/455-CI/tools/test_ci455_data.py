"""Tests for picking and comparing the 455-CI results (ci455_data.py).

A session is one day's run of one scenario (Saturday: MLPerf Endpoint,
Wednesday: 8K/1K on the previous Saturday's image), keyed by its test date."""

from ci455_data import (
    acc_cell,
    accuracy_history,
    models,
    perf_cells,
    perf_trend,
    shots_text,
)


def perf_row(
    date,
    conc,
    status="ok",
    tput="100",
    inter="50",
    itl="",
    tpot="",
    scenario="endpoint",
    model="kimi-k3",
    gpus="8",
    error="",
    image_date=None,
    parallel="",
):
    return {
        "image_date": image_date or date,
        "test_date": date,
        "scenario": scenario,
        "model": model,
        "gpus": gpus,
        "parallel": parallel,
        "concurrency": str(conc),
        "status": status,
        "tok_s_per_gpu": tput,
        "interactivity": inter,
        "itl_p50_ms": itl,
        "tpot_mean_ms": tpot,
        "error": error,
    }


def acc_row(
    date,
    status="ok",
    flexible="0.95",
    strict="0.94",
    scenario="endpoint",
    model="kimi-k3",
    error="",
    image_date=None,
):
    return {
        "image_date": image_date or date,
        "test_date": date,
        "scenario": scenario,
        "model": model,
        "status": status,
        "gsm8k": flexible,
        "gsm8k_strict": strict,
        "error": error,
    }


def test_perf_cells_compare_with_the_newest_earlier_success_not_the_failure_after_it():
    rows = [
        perf_row("2026-10-24", 64, tput="420", inter="39"),
        perf_row("2026-10-31", 64, tput="400", inter="40"),
        perf_row("2026-11-07", 64, status="fail", tput="", inter="", error="HIP error"),
        perf_row("2026-11-14", 64, tput="380", inter="42"),
    ]
    _, c64 = perf_cells(rows, "endpoint", "kimi-k3", "2026-11-14")
    assert (c64.status, c64.value, c64.second) == ("ok", 380.0, 42.0)
    assert (c64.prev, c64.prev_second, c64.prev_date) == (400.0, 40.0, "2026-10-31")
    assert (c64.prev_failed, c64.gpus) == (True, 8)
    assert round(c64.delta, 4) == -0.05


def test_a_wednesday_session_on_a_saturday_image_is_keyed_by_its_test_date():
    rows = [
        perf_row(
            "2026-11-11",
            4,
            scenario="8k1k",
            model="glm-5.2",
            tput="2400",
            tpot="12",
            image_date="2026-11-07",
        ),
        perf_row(
            "2026-11-18",
            4,
            scenario="8k1k",
            model="glm-5.2",
            tput="2500",
            tpot="12",
            image_date="2026-11-14",
        ),
    ]
    c4, _ = perf_cells(rows, "8k1k", "glm-5.2", "2026-11-18")
    assert (c4.value, c4.prev, c4.prev_date) == (2500.0, 2400.0, "2026-11-11")


def test_a_concurrency_without_a_row_in_the_session_is_missing():
    c4, _ = perf_cells(
        [perf_row("2026-11-14", 64)], "endpoint", "kimi-k3", "2026-11-14"
    )
    assert (c4.status, c4.value, c4.delta) == ("missing", None, None)


def test_a_row_marked_ok_but_without_a_number_is_missing_not_failed():
    c4, _ = perf_cells(
        [perf_row("2026-11-14", 4, tput="")], "endpoint", "kimi-k3", "2026-11-14"
    )
    assert (c4.status, c4.value) == ("missing", None)


def test_a_failed_point_keeps_its_error_and_has_no_value():
    rows = [
        perf_row("2026-11-07", 4, tput="60"),
        perf_row("2026-11-14", 4, status="fail", tput="", error="RuntimeError: boom"),
    ]
    c4, _ = perf_cells(rows, "endpoint", "kimi-k3", "2026-11-14")
    assert (c4.status, c4.value, c4.prev, c4.error) == (
        "fail",
        None,
        60.0,
        "RuntimeError: boom",
    )


def test_the_last_row_of_a_rerun_wins():
    rows = [
        perf_row("2026-11-14", 4, status="fail", tput=""),
        perf_row("2026-11-14", 4, tput="70"),
    ]
    c4, _ = perf_cells(rows, "endpoint", "kimi-k3", "2026-11-14")
    assert (c4.status, c4.value) == ("ok", 70.0)


def test_8k1k_cells_carry_the_itl_p50_as_their_second_metric():
    rows = [
        perf_row(
            "2026-11-18",
            4,
            scenario="8k1k",
            model="glm-5.2",
            gpus="4",
            tput="2500",
            inter="",
            itl="12.1",
            tpot="12.5",
        )
    ]
    c4, _ = perf_cells(rows, "8k1k", "glm-5.2", "2026-11-18")
    assert (c4.value, c4.second, c4.gpus) == (2500.0, 12.1, 4)


def test_perf_cells_ignore_other_models_and_later_sessions():
    rows = [
        perf_row("2026-11-14", 4, model="deepseek-r1", tput="1"),
        perf_row("2026-11-21", 4, tput="2"),
        perf_row("2026-11-14", 4, tput="3"),
    ]
    c4, _ = perf_cells(rows, "endpoint", "kimi-k3", "2026-11-14")
    assert (c4.value, c4.prev) == (3.0, None)


def test_perf_trend_lists_each_session_the_model_ran_with_none_for_a_failure():
    rows = [
        perf_row("2026-10-31", 64, tput="400"),
        perf_row("2026-11-07", 4, tput="60"),
        perf_row("2026-11-07", 64, status="fail", tput=""),
        perf_row("2026-11-14", 64, tput="410"),
        perf_row("2026-11-21", 64, tput="999"),
    ]
    assert perf_trend(rows, "endpoint", "kimi-k3", 64, "2026-11-14") == [
        ("2026-10-31", 400.0),
        ("2026-11-07", None),
        ("2026-11-14", 410.0),
    ]


def test_perf_trend_keeps_the_twelve_newest_sessions():
    days = [f"2026-08-{d:02d}" for d in range(1, 15)]
    rows = [perf_row(d, 4) for d in days]
    assert [
        d for d, _ in perf_trend(rows, "endpoint", "kimi-k3", 4, "2026-08-14")
    ] == days[2:]


def test_acc_cell_compares_with_the_newest_earlier_success():
    rows = [
        acc_row("2026-10-31", flexible="0.95"),
        acc_row("2026-11-07", status="fail", flexible="", strict="", error="HIP error"),
        acc_row("2026-11-14", flexible="0.90", strict="0.89"),
    ]
    cell = acc_cell(rows, "endpoint", "kimi-k3", "2026-11-14")
    assert (
        cell.status,
        cell.value,
        cell.strict,
        cell.prev,
        cell.prev_date,
        cell.prev_failed,
    ) == ("ok", 0.90, 0.89, 0.95, "2026-10-31", True)
    assert round(cell.delta, 4) == -0.05


def test_acc_cell_of_a_model_not_run_in_the_session_is_missing():
    cell = acc_cell([acc_row("2026-11-07")], "endpoint", "kimi-k3", "2026-11-14")
    assert (cell.status, cell.value, cell.prev, cell.delta) == (
        "missing",
        None,
        0.95,
        None,
    )


def test_accuracy_history_keeps_a_failed_session_as_a_gap():
    rows = [
        acc_row("2026-10-31"),
        acc_row("2026-11-07", status="fail", flexible="", strict=""),
        acc_row("2026-11-14"),
    ]
    hist = accuracy_history(rows, "endpoint", "kimi-k3", "2026-11-14")
    assert [(h.date, h.flexible, h.strict) for h in hist] == [
        ("2026-10-31", 0.95, 0.94),
        ("2026-11-07", None, None),
        ("2026-11-14", 0.95, 0.94),
    ]


def test_accuracy_history_keeps_the_twelve_newest_sessions_and_the_last_rerun():
    days = [f"2026-08-{d:02d}" for d in range(1, 15)]
    rows = [acc_row(d, flexible="0.90") for d in days] + [
        acc_row("2026-08-14", flexible="0.93")
    ]
    hist = accuracy_history(rows, "endpoint", "kimi-k3", "2026-08-14")
    assert [h.date for h in hist] == days[2:]
    assert hist[-1].flexible == 0.93


def test_a_cell_carries_its_session_parallelism_or_else_the_last_one_recorded():
    rows = [
        perf_row("2026-11-07", 4, parallel="tp8dcp8"),
        perf_row("2026-11-07", 64, parallel="tp8dcp8"),
        perf_row("2026-11-14", 4, parallel="tp8dcp8ep8"),
        perf_row("2026-11-14", 64, status="fail", tput="", parallel=""),
    ]
    c4, c64 = perf_cells(rows, "endpoint", "kimi-k3", "2026-11-14")
    assert (c4.parallel, c64.parallel) == ("tp8dcp8ep8", "tp8dcp8")


def test_a_replaced_model_is_listed_until_its_successor_has_a_result():
    rows = [
        perf_row("2026-12-02", 64, model="qwen-35b-a3b"),
        perf_row("2026-12-05", 64, model="qwen3.6-35b-a3b"),
    ]

    def slugs(date):
        return {s for s, _ in models("endpoint", date, rows)} & {
            "qwen-35b-a3b",
            "qwen3.6-35b-a3b",
        }

    assert slugs("2026-12-02") == {"qwen-35b-a3b"}  # a rebuilt older report
    assert slugs("2026-12-05") == {"qwen3.6-35b-a3b"}
    assert slugs("2026-12-09") == {"qwen3.6-35b-a3b"}  # still listed when it has no row


def test_acc_cell_and_history_carry_the_few_shot_count_of_the_row():
    rows = [
        {**acc_row("2026-11-07"), "num_fewshot": "3"},
        {**acc_row("2026-11-14"), "num_fewshot": "5"},
    ]
    assert acc_cell(rows, "endpoint", "kimi-k3", "2026-11-14").shots == "5"
    hist = accuracy_history(rows, "endpoint", "kimi-k3", "2026-11-14")
    assert [h.shots for h in hist] == ["3", "5"]


def test_shots_text_names_one_count_or_all_of_them():
    assert shots_text(["3", "3"]) == "3-shot"
    assert shots_text(["5", "3", ""]) == "3- and 5-shot"
    assert shots_text(["5", "3", "4"]) == "3-, 4- and 5-shot"
    assert shots_text(["", "n/a"]) is None


def test_perf_cells_read_the_speed_over_every_generated_token_from_the_note():
    note = "every generated token: {} tok/s/GPU, TPOT p50 40.0 ms, reasoning 65.7% (tools/every_token.py)"
    rows = [
        {**perf_row("2026-11-07", 64, tput="80.14"), "note": note.format("284.31")},
        {**perf_row("2026-11-14", 64, tput="92.59"), "note": note.format("292.18")},
    ]
    (cell,) = perf_cells(rows, "endpoint", "kimi-k3", "2026-11-14", concurrencies=(64,))
    assert (cell.all_tokens, cell.prev_all_tokens, cell.by_all_tokens) == (
        292.18,
        284.31,
        True,
    )
    assert round(cell.delta, 3) == 0.155  # the client's tps
    assert round(cell.judged_delta, 3) == 0.028  # judged over every generated token


def test_without_the_speed_in_both_sessions_a_change_is_judged_by_the_client_tps():
    rows = [
        perf_row("2026-11-07", 64, tput="80"),
        {
            **perf_row("2026-11-14", 64, tput="92"),
            "note": "every generated token: 292.18 tok/s/GPU (tools/every_token.py)",
        },
    ]
    (cell,) = perf_cells(rows, "endpoint", "kimi-k3", "2026-11-14", concurrencies=(64,))
    assert (cell.all_tokens, cell.prev_all_tokens, cell.by_all_tokens) == (
        292.18,
        None,
        False,
    )
    assert cell.judged_delta == cell.delta
