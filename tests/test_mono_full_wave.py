# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``runtime.isa`` reads a kernel's code whole or raises, and
``runtime.full_wave`` holds a build's whole-wave ``lane_max`` reductions to
the whole wave and to having found them, on disassembly text (no FlyDSL; the
compile-only controls are ``test_mono_full_wave_control.py``)."""

import pytest

from atom.mono.runtime.full_wave import check_full_wave_code, partial_exec_folds
from atom.mono.runtime.isa import (
    IsaError,
    launcher_code_objects,
    parse,
    scaled_mfma_text,
)

BASE = 0x1600
VOP = "7E000000"  # one word of a VALU op: the reader only counts its words
DPP = "7E000000 00000000"
FOLD = ("v_max_i32_dpp v1, v1, v1 row_ror:1 row_mask:0xf bank_mask:0xf", DPP)
ENDPGM = ("s_endpgm", "BF810000")


def _text(lines, base=BASE):
    """objdump -d text of ``lines`` [(instruction, encoding words)] from
    ``base``, and its .text section."""
    out = ["k.co:\tfile format elf64-amdgpu", "", "Disassembly of section .text:", ""]
    out.append(f"{base:016x} <k>:")
    at = base
    for insn, words in lines:
        out.append(f"\t{insn:<60}// {at:012X}: {words}")
        at += 4 * len(words.split())
    return "\n".join(out) + "\n", {".text": (base, at - base)}


def _code(lines):
    return parse(*_text(lines))


def _branch(op: str, simm16: int) -> tuple[str, str]:
    """A SOPP branch: its text as objdump prints it (the unsigned immediate)."""
    opcode = {"s_branch": 0x02, "s_cbranch_execz": 0x08, "s_cbranch_execnz": 0x09}[op]
    return f"{op} {simm16}", f"BF{0x80 | opcode:02X}{simm16:04X}"


# ------------------------------------------------------------------ the reader
def test_empty_text_raises():
    with pytest.raises(IsaError, match="no instruction"):
        parse("", {".text": (BASE, 4)})


def test_an_unknown_line_raises():
    text, sections = _text([("v_mov_b32_e32 v0, 0", VOP), ENDPGM])
    with pytest.raises(IsaError, match="not an instruction"):
        parse(text + "\t\t...\n", sections)


def test_an_undecoded_word_raises():
    with pytest.raises(IsaError, match="undecoded"):
        _code([("<unknown>", VOP), ENDPGM])


def test_a_scaled_mfma_objdump_splits_is_read_as_one():
    """ROCm 7.1.1's objdump prints a scaled MFMA's first word as ``.long``
    after its ld_scale prefix and reads its second word as a VALU op of its
    own: read back as one 16-byte instruction, its operands those LLVM's own
    disassembler prints for these words (FlyDSL's LLVM, the reference text
    below); a ``.long`` anywhere else raises."""
    split = [
        ("v_mfma_ld_scale_b32 v25, v8 op_sel_hi:[0,0]", "D3AC0000 00021119"),
        (".long 0xd3ad0c12", "D3AD0C12"),
        ("v_sub_f32_e32 v37, v250, v106", "044AD5FA"),
        ENDPGM,
    ]
    mfma = _code(split)[0]
    assert (mfma.addr, mfma.size) == (BASE, 16)
    assert (mfma.op, mfma.args) == (
        "v_mfma_scale_f32_16x16x128_f8f6f4",
        "v[18:21], v[250:253], v[106:113], v[18:21], v25, v8 op_sel_hi:[0,0,0] cbsz:4",
    )
    with pytest.raises(IsaError, match="undecoded"):
        _code([("v_mov_b32_e32 v0, 0", VOP), *split[1:]])


@pytest.mark.parametrize(
    "words, text",
    [  # LLVM's disassembly (FlyDSL's) of scaled MFMAs in a V4.1 DP K2 build
        ((0xD3AC0000, 0x00021100, 0xD3AD0C00, 0x0203259A),
         "v[0:3], v[154:157], v[146:153], 0, v0, v8 op_sel_hi:[0,0,0] cbsz:4"),
        ((0xD3AC0000, 0x00031D09, 0xD3AD0C00, 0x040325A4),
         "v[0:3], v[164:167], v[146:153], v[0:3], v9, v142 op_sel_hi:[0,0,0] cbsz:4"),
    ],
)  # fmt: skip
def test_scaled_mfma_operands_match_llvms_disassembly(words, text):
    assert scaled_mfma_text(words) == ("v_mfma_scale_f32_16x16x128_f8f6f4", text)


@pytest.mark.parametrize(
    "words",
    [
        (0xD3AC0800, 0x00021100, 0xD3AD0C00, 0x0203259A),  # a scale byte select
        (0xD3AC0000, 0x00021100, 0xD3AD8C00, 0x0203259A),  # AGPR accumulators
        (0xD3AC0000, 0x00021100, 0xD3B00C00, 0x0203259A),  # another opcode
    ],
)
def test_a_scaled_mfma_not_spelled_out_raises(words):
    with pytest.raises(IsaError, match="not spelled out"):
        scaled_mfma_text(words)


def test_an_indirect_jump_raises():
    with pytest.raises(IsaError, match="indirect jump s_setpc_b64"):
        _code([("s_setpc_b64 s[0:1]", "BE801D00"), ENDPGM])


def test_a_long_branch_is_a_direct_branch():
    """LLVM's long branch: s_getpc_b64, the offset from the next address added
    to it, s_setpc_b64; its target what the adds make."""
    code = _code(
        [
            ("s_getpc_b64 s[98:99]", "BEE21C00"),
            ("s_add_u32 s98, s98, 0x1c", "8062FF62 0000001C"),
            ("s_addc_u32 s99, s99, 0", "8263FF63 00000000"),
            ("s_setpc_b64 s[98:99]", "BE801D62"),
            FOLD,
            ENDPGM,
        ]
    )
    assert code[3].target == code[5].addr == BASE + 4 + 0x1C  # the s_endpgm
    with pytest.raises(RuntimeError, match="no flow reaches it"):
        partial_exec_folds(code)


def test_a_gap_in_the_code_raises():
    text, sections = _text([("v_mov_b32_e32 v0, 0", VOP), ENDPGM])
    with pytest.raises(IsaError, match="ends at"):
        parse(text.replace(f"{BASE + 4:012X}", f"{BASE + 8:012X}"), sections)


def test_code_short_of_its_section_raises():
    text, _ = _text([("v_mov_b32_e32 v0, 0", VOP), ENDPGM])
    with pytest.raises(IsaError, match="read to"):
        parse(text, {".text": (BASE, 16)})


def test_a_branch_target_is_its_encoded_offset():
    """objdump prints a backward branch's immediate unsigned (65534 is -2
    words): the target is the encoding's, not the text's."""
    code = _code([("v_mov_b32_e32 v0, 0", VOP), _branch("s_branch", 0xFFFE), ENDPGM])
    assert code[1].target == BASE  # (BASE + 4) + 4 - 2 * 4
    assert code[0].target is None and code[2].target is None


# ------------------------------------------------------------------ the check
def test_a_fold_with_the_whole_wave_passes():
    check_full_wave_code(_code([FOLD, ENDPGM]), traced=1, where="k")


def test_a_fold_under_and_saveexec_is_reported():
    code = _code(
        [
            ("v_cmp_gt_u32_e32 vcc, 32, v0", VOP),
            ("s_and_saveexec_b64 s[0:1], vcc", "BE802000"),
            FOLD,
            ("s_or_b64 exec, exec, s[0:1]", "87FE007E"),
            ENDPGM,
        ]
    )
    assert partial_exec_folds(code) == [
        f"lane_max (v_max_i32_dpp row_ror:1) at {BASE + 8:#x}"
    ]
    with pytest.raises(RuntimeError, match="under a partial exec mask"):
        check_full_wave_code(code, traced=1, where="k")


def test_a_fold_no_flow_reaches_raises():
    code = _code([_branch("s_branch", 2), FOLD, ENDPGM])
    with pytest.raises(RuntimeError, match="no flow reaches it"):
        partial_exec_folds(code)


def test_a_branch_out_of_the_code_raises():
    code = _code([FOLD, _branch("s_cbranch_execz", 0x40), ENDPGM])
    with pytest.raises(RuntimeError, match="is no instruction of the code"):
        partial_exec_folds(code)


def _if_else_off_an_exec_copy(fold_in_else: bool):
    """LLVM's if / else split off a copy of exec (the condition from an SGPR
    spill): then = copy & cond, else = then ^ copy, exec = then, then
    ``s_or_saveexec`` / ``s_xor exec`` into the else, ``s_or exec`` after;
    a fold in the else or after the join."""
    body = ("v_mov_b32_e32 v1, 0", VOP)
    return _code(
        [
            ("s_mov_b64 s[4:5], exec", "BE84017E"),
            ("v_cmp_gt_u32_e64 s[12:13], 32, v0", "D0CC000C 000200A0"),
            ("s_and_b64 s[12:13], s[4:5], s[12:13]", "868C0C04"),
            ("s_xor_b64 s[4:5], s[12:13], s[4:5]", "8884040C"),
            ("s_mov_b64 exec, s[12:13]", "BEFE010C"),
            ("s_or_saveexec_b64 s[4:5], s[4:5]", "BE842104"),
            ("s_xor_b64 exec, exec, s[4:5]", "88FE047E"),
            FOLD if fold_in_else else body,
            ("s_or_b64 exec, exec, s[4:5]", "87FE047E"),
            body if fold_in_else else FOLD,
            ENDPGM,
        ]
    )


def test_a_fold_after_an_if_else_off_an_exec_copy_passes():
    check_full_wave_code(_if_else_off_an_exec_copy(False), traced=1, where="k")


def test_a_fold_in_the_else_of_an_if_off_an_exec_copy_is_reported():
    with pytest.raises(RuntimeError, match="under a partial exec mask"):
        check_full_wave_code(_if_else_off_an_exec_copy(True), traced=1, where="k")


def _divergent_loop(fold_before_the_join: bool):
    """LLVM's divergent loop (SI_LOOP / SI_END_CF): the break mask cleared,
    each pass ``s_or`` the lanes done into it and ``s_andn2`` them out of
    exec, ``execnz`` back; ``s_or exec`` of the break mask after. A fold after
    that join, or one between the loop's exit and the join (exec not given
    back)."""
    join = ("s_or_b64 exec, exec, s[4:5]", "87FE047E")
    return _code(
        [
            ("s_mov_b64 s[4:5], 0", "BE840180"),
            ("v_cmp_gt_u32_e32 vcc, 32, v0", VOP),
            ("s_and_b64 s[20:21], exec, vcc", "86946A7E"),
            ("s_or_b64 s[4:5], s[20:21], s[4:5]", "87840414"),
            ("s_andn2_b64 exec, exec, s[4:5]", "89FE047E"),
            _branch("s_cbranch_execnz", 0xFFFB),
            *((FOLD, join) if fold_before_the_join else (join, FOLD)),
            ENDPGM,
        ]
    )


def test_a_fold_after_a_divergent_loop_joins_passes():
    code = _divergent_loop(False)
    assert code[5].target == code[1].addr
    check_full_wave_code(code, traced=1, where="k")


def test_a_fold_after_a_divergent_loop_before_its_join_is_reported():
    with pytest.raises(RuntimeError, match="under a partial exec mask"):
        check_full_wave_code(_divergent_loop(True), traced=1, where="k")


def test_fewer_folds_than_traced_raises():
    with pytest.raises(
        RuntimeError, match="1 whole-wave reductions found in the code, 2 traced"
    ):
        check_full_wave_code(_code([FOLD, ENDPGM]), traced=2, where="k")


def test_the_u32_asm_is_one_fold():
    steps = ("row_shr:1 bound_ctrl:1", "row_shr:2 bound_ctrl:1", "row_shr:4 bound_ctrl:1",
             "row_shr:8 bound_ctrl:1", "row_bcast:15 row_mask:0xa", "row_bcast:31 row_mask:0xc")  # fmt: skip
    asm = [
        line
        for ctrl in steps
        for line in (("s_nop 1", "BF800001"), (f"v_max_u32_dpp v2, v2, v2 {ctrl}", DPP))
    ]
    check_full_wave_code(_code([*asm, ENDPGM]), traced=1, where="k")
    with pytest.raises(RuntimeError, match="0 whole-wave reductions found"):
        check_full_wave_code(_code([*asm[2:], ENDPGM]), traced=1, where="k")


def test_a_launcher_without_a_binary_raises():
    launcher = type("Uncompiled", (), {"_mem_cache": {}})()
    with pytest.raises(IsaError, match="no compiled binary"):
        launcher_code_objects(launcher)
