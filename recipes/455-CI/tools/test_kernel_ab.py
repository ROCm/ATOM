"""Tests for kernel_ab.py: the shape lists it builds from model_configs, and the --run_config logs it reads."""

import csv
import os

import kernel_ab


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def test_shapes_take_the_models_gfx1250_rows_once(tmp_path):
    cfg = tmp_path / "aiter" / "configs"
    write(cfg / "bf16_untuned_gemm.csv", "M,N,K\n")
    write(
        cfg / "a8w8_blockscale_mxscale_bpreshuffle_untuned_gemm.csv",
        "M,N,K,w_scale_block\n",
    )
    write(
        cfg / "model_configs" / "kimik3_bf16_untuned_gemm.csv", "M,N,K\n1,3584,7168\n"
    )
    write(
        cfg / "model_configs" / "kimik3_bf16_tuned_gemm.csv",
        "gfx,cu_num,M,N,K,us\ngfx1250,256,1,3584,7168,5\ngfx950,256,2,3584,7168,5\ngfx1250,256,4,3584,7168,5\n",
    )
    write(
        cfg / "model_configs" / "dsv41_bf16_tuned_gemm.csv",
        "gfx,cu_num,M,N,K,us\ngfx1250,256,8,64,64,5\n",
    )
    out = tmp_path / "out"
    out.mkdir()
    kernel_ab.shapes(str(tmp_path), "kimik3", str(out))
    with open(out / "shapes_bf16.csv") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["M", "N", "K"]
    assert sorted(rows[1:]) == [
        ["1", "3584", "7168"],
        ["4", "3584", "7168"],
    ]  # gfx950 and dsv41 rows left out
    assert not (out / "shapes_a8w8_blockscale_mxscale_bpreshuffle.csv").exists()
    assert (out / "families.txt").read_text() == "bf16 gradlib/gradlib/gemm_tuner.py\n"


def test_load_keeps_ok_rows_only(tmp_path):
    log = tmp_path / "run.log"
    write(
        log,
        "(16, 7168, 14336, 128x128)              |     200.19 |       OK\n"
        "keys: gfx=gfx1250, cu_num=256, M=16\n"
        "(32, 7168, 14336, 128x128)              |        N/A |    error\n"
        "(1, 7168, 4096, torch.bfloat16, bias=False) |       5.78 |       OK\n",
    )
    assert kernel_ab.load(str(log)) == {
        (16, 7168, 14336, "128x128"): 200.19,
        (1, 7168, 4096, "torch.bfloat16, bias=False"): 5.78,
    }


def test_shapes_lists_the_models_uncovered_tables(tmp_path, capsys):
    cfg = tmp_path / "aiter" / "configs"
    write(cfg / "bf16_untuned_gemm.csv", "M,N,K\n")
    write(
        cfg / "a8w8_blockscale_mxscale_bpreshuffle_untuned_gemm.csv",
        "M,N,K,w_scale_block\n",
    )
    write(
        cfg / "model_configs" / "a8w8_bpreshuffle_tuned_gemm_minimax_m3.csv",
        "gfx,cu_num,M,N,K,us\ngfx1250,256,1,64,64,5\ngfx950,256,1,64,64,5\n",
    )
    out = tmp_path / "out"
    out.mkdir()
    kernel_ab.shapes(str(tmp_path), "minimax_m3", str(out))
    assert (
        "not covered: a8w8_bpreshuffle_tuned_gemm_minimax_m3.csv (1 gfx1250 rows)"
        in capsys.readouterr().out
    )


def test_compare_drops_only_times_below_the_peak(tmp_path, capsys):
    row = "({}, {}, {}, 128x128) | {} | OK\n"
    write(
        tmp_path / "old.log",
        row.format(16, 7168, 14336, 200.0) + row.format(16384, 67584, 7168, 2689.0),
    )
    write(
        tmp_path / "new.log",
        row.format(16, 7168, 14336, 10.5) + row.format(16384, 67584, 7168, 20.6),
    )
    kernel_ab.compare(str(tmp_path / "old.log"), str(tmp_path / "new.log"))
    out = capsys.readouterr().out
    # 20x faster at M16 is real (an untuned shape got a row); 20.6 us at M16384 is 770 PFLOPS
    assert "left out: 1, e.g. [(16384, 67584, 7168, '128x128')]" in out
    assert "geomean 0.052" in out


def test_compare_with_one_shape_left(tmp_path, capsys):
    row = "(16, 7168, 14336, 128x128) | {} | OK\n"
    for name, us in (("old", 200.0), ("new", 10.5), ("rep", 199.0)):
        write(tmp_path / f"{name}.log", row.format(us))
    kernel_ab.compare(*(str(tmp_path / f"{x}.log") for x in ("old", "new", "rep")))
    out = capsys.readouterr().out
    assert "noise (old repeat / old): 1 shapes, p50 0.995" in out
    assert "geomean 0.052, p50 0.052" in out
