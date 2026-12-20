# 455-CI debug patch (2026-12-20, not for merge): ATOM_DEBUG_WARMUP_REPEAT=N makes ModelRunner.warmup_model run the
# peak-prefill dummy forward N times (fresh sequences each time, a synchronize and a log line after each), to tell
# whether the DP4 startup stall is specific to the first forward. usage: patch_warmup_repeat_1220.py <in> <out>
import sys
src = open(sys.argv[1]).read()
anchor = "        self.forward(dummy_batch)\n        sp_mega_moe = getattr(self, \"sp_mega_moe\", None)\n"
assert src.count(anchor) == 1, "anchor not found exactly once"
loop = '''        self.forward(dummy_batch)
        _debug_repeat = int(os.environ.get("ATOM_DEBUG_WARMUP_REPEAT", "1"))
        for _rep in range(1, _debug_repeat):
            torch.cuda.synchronize()
            logger.warning(f"{self.label}: debug warmup forward {_rep}/{_debug_repeat} done")
            self.tokenID_processor.clean()
            _seqs = [Sequence([0] * seq_len, block_size=self.block_size) for _ in range(num_seqs)]
            for _seq in _seqs:
                _seq.type = SequenceType.PREFILL
            self.forward(
                ScheduledBatch(
                    seqs={_seq.id: _seq for _seq in _seqs},
                    num_scheduled_tokens=num_scheduled_tokens,
                    total_tokens_num=total_tokens_num,
                    total_tokens_num_prefill=total_tokens_num,
                    total_seqs_num=num_seqs,
                    total_seqs_num_prefill=num_seqs,
                    is_dummy_run=True,
                )
            )
        if _debug_repeat > 1:
            torch.cuda.synchronize()
            logger.warning(f"{self.label}: debug warmup forward {_debug_repeat}/{_debug_repeat} done")
        sp_mega_moe = getattr(self, "sp_mega_moe", None)
'''
open(sys.argv[2], "w").write(src.replace(anchor, loop))
print("patched")
