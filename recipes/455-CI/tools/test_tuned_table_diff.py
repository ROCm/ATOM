"""Tests for tuned_table_diff.py on two made-up aiter/configs trees (dir: mode, no git)."""

import os
import subprocess
import sys

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned_table_diff.py")
GROUPED_COLS = "gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,ep_fused,q_type,use_g1u1,doweight_stage1,tile_m,tile_n,us"


def tree(root, files):
    """files: {path under aiter/configs: csv text}; every tree carries the two untuned headers."""
    files = {
        "untuned_grouped_fmoe.csv": "cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1,ep_fused\n",
        "bf16_untuned_gemm.csv": "M,N,K\n",
        **files,
    }
    for name, text in files.items():
        p = os.path.join(root, "aiter", "configs", name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
    return f"dir:{root}"


def run(old, new, *args):
    r = subprocess.run(
        [sys.executable, TOOL, "-", old, new, *args],
        capture_output=True,
        text=True,
        check=False,
    )
    return r.returncode, r.stdout


def bf16(rows):
    return "gfx,cu_num,M,N,K,kernelName,us\n" + "".join(
        f"gfx1250,256,{m},{n},{k},{kn},{us}\n" for m, n, k, kn, us in rows
    )


def grouped(rows):
    # token, expert, ep_fused, tile_m, us
    return (
        GROUPED_COLS
        + "\n"
        + "".join(
            f"gfx1250,256,{t},3584,3072,{e},16,ActivationType.Situv2,torch.bfloat16,fp4,fp4,{ep},QuantType.per_1x32,1,0,{tm},256,{us}\n"
            for t, e, ep, tm, us in rows
        )
    )


def test_unchanged(tmp_path):
    files = {
        "model_configs/kimik3_bf16_tuned_gemm.csv": bf16([(1, 3584, 7168, "a", 5)])
    }
    code, out = run(
        tree(tmp_path / "o", files), tree(tmp_path / "n", files), "--model", "kimik3"
    )
    assert code == 0 and "UNCHANGED" in out


def test_removed_and_changed_rows(tmp_path):
    old = tree(
        tmp_path / "o",
        {
            "model_configs/kimik3_bf16_tuned_gemm.csv": bf16(
                [(1, 3584, 7168, "a", 5), (2, 3584, 7168, "a", 5)]
            )
        },
    )
    new = tree(
        tmp_path / "n",
        {"model_configs/kimik3_bf16_tuned_gemm.csv": bf16([(1, 3584, 7168, "b", 5)])},
    )
    code, out = run(old, new, "--model", "kimik3")
    assert code == 1
    line = next(
        x
        for x in out.splitlines()
        if x.strip().startswith("kimik3_bf16_tuned_gemm.csv")
    )
    assert line.split()[1:] == ["0", "1", "1", "0"]  # added, removed, changed, us only
    assert "kernelName: a -> b" in out


def test_model_filter_ignores_other_files(tmp_path):
    old = tree(
        tmp_path / "o",
        {"model_configs/dsv41_bf16_tuned_gemm.csv": bf16([(1, 64, 64, "a", 5)])},
    )
    new = tree(tmp_path / "n", {"model_configs/dsv41_bf16_tuned_gemm.csv": bf16([])})
    assert run(old, new, "--model", "kimik3")[0] == 0
    assert run(old, new)[0] == 1  # no --model: every file counts


def test_duplicate_key_across_files(tmp_path):
    k3 = {"model_configs/kimik3_bf16_tuned_gemm.csv": bf16([(1, 3584, 7168, "k3", 5)])}
    old = tree(tmp_path / "o", k3)
    new = tree(
        tmp_path / "n",
        {
            **k3,
            "model_configs/other_bf16_tuned_gemm.csv": bf16([(1, 3584, 7168, "x", 1)]),
        },
    )
    code, out = run(old, new, "--model", "kimik3")
    assert code == 1 and "duplicate keys on selected rows: 1" in out


def test_grouped_pick_taken_by_a_wildcard_row_of_another_file(tmp_path):
    k3 = {
        "model_configs/kimik3_gfx1250_tuned_grouped_fmoe.csv": grouped(
            [(64, 896, "", 64, 50)]
        )
    }
    old = tree(tmp_path / "o", k3)
    # a faster row elsewhere that leaves expert blank matches K3's key and wins on us
    new = tree(
        tmp_path / "n",
        {
            **k3,
            "model_configs/zz_tuned_grouped_fmoe.csv": grouped([(64, "", "", 128, 10)]),
        },
    )
    code, out = run(old, new, "--model", "kimik3")
    assert code == 1 and "1 changed, 1 from another file" in out


def test_grouped_newly_answered_key_is_not_a_change(tmp_path):
    old = tree(
        tmp_path / "o",
        {"model_configs/kimik3_gfx1250_tuned_grouped_fmoe.csv": grouped([])},
    )
    new = tree(
        tmp_path / "n",
        {
            "model_configs/kimik3_gfx1250_tuned_grouped_fmoe.csv": grouped(
                [(64, 896, "", 64, 50)]
            )
        },
    )
    code, out = run(old, new, "--model", "kimik3")
    assert code == 0 and "0 changed, 0 from another file, 1 newly answered" in out


def test_family_deleted_in_new_tree_is_still_compared(tmp_path):
    old = tree(
        tmp_path / "o",
        {
            "a8_untuned_gemm.csv": "M,N,K\n",
            "model_configs/kimik3_a8_tuned_gemm.csv": bf16([(1, 64, 64, "a", 5)]),
        },
    )
    new = tree(tmp_path / "n", {})
    code, out = run(old, new, "--model", "kimik3")
    assert code == 1 and "== a8_tuned_gemm" in out
