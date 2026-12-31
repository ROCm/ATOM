# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

import csv
import json

import pytest

from tools.magi2 import ratings


@pytest.fixture
def panel(tmp_path):
    key = tmp_path / "key.json"
    folder = tmp_path / "votes"
    key.write_text(
        json.dumps(
            {
                "cat": {"left": "ref", "right": "new"},
                "speech": {"left": "new", "right": "ref"},
            }
        )
    )
    args = [str(key), str(folder), "--run-id", "demo"]
    ratings.main(["template", *args])
    for i, path in enumerate(sorted(folder.glob("*.csv"))):
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert {row["pair_id"] for row in rows} == {"cat", "speech"}
        assert "ref" not in path.read_text() and "new" not in path.read_text()
        for row in rows:
            row.update(
                visual="R",
                audio="T",
                sync=("L", "R", "NA")[i],
                prompt="NA",
                severe_side=("L", "BOTH", "")[i],
                timestamp_s="0.1",
                notes="no dialogue",
            )
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ratings.FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    return args, folder


def test_blind_majorities(panel, capsys):
    args, _ = panel
    ratings.main(["report", *args])
    data = json.loads(capsys.readouterr().out)
    assert data["counts"] == {
        "visual": {"win": 1, "loss": 1},
        "audio": {"tie": 2},
        "sync": {"unresolved": 2},
        "prompt": {"NA": 2},
    }
    assert data["pairs"]["cat"]["severe_majority"] == ["ref"]
    assert data["pairs"]["speech"]["severe_majority"] == ["new"]
    assert data["pairs"]["speech"]["severe_votes"] == {"ref": 1, "new": 2}


@pytest.mark.parametrize(
    "issue", ["missing", "duplicate", "wrong_run", "blank", "time", "absent"]
)
def test_reject_invalid_ballots(panel, issue):
    args, folder = panel
    path = folder / "r1.csv"
    header, a, b = path.read_text().splitlines()
    if issue == "absent":
        path.rename(folder / "r1.old")
    else:
        b = {
            "missing": "",
            "duplicate": a,
            "wrong_run": b.replace("demo", "bad"),
            "blank": b.replace(",T,", ",,"),
            "time": b.replace("0.1", "nan"),
        }[issue]
        path.write_text(f"{header}\n{a}\n{b}")
    with pytest.raises(SystemExit) as error:
        ratings.main(["report", *args])
    assert error.value.code == 2
