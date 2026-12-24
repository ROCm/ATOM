# SPDX-License-Identifier: MIT
"""Unit tests for ATOM prefill IOD draft-gating and reload refusal."""

import os
import unittest
from unittest.mock import patch

import torch

from atom.utils.forward_context import Context, ForwardContext


class PrefillIODAtomWiringTests(unittest.TestCase):
    def test_forward_context_is_draft_checker(self):
        fc_empty = ForwardContext()
        checker = lambda fc: bool(
            getattr(getattr(fc, "context", None), "is_draft", False)
        )
        self.assertFalse(checker(fc_empty))

        pos = torch.zeros(4, dtype=torch.int64)
        fc_main = ForwardContext(context=Context(positions=pos, is_draft=False))
        fc_draft = ForwardContext(context=Context(positions=pos, is_draft=True))
        self.assertFalse(checker(fc_main))
        self.assertTrue(checker(fc_draft))

    def test_reload_policy_refuses_when_prefill_iod_enabled(self):
        from atom.rollout.reload_policy import ReloadPolicyMixin

        class _DummyRunner(ReloadPolicyMixin):
            _dep4_phase2 = False

        runner = _DummyRunner()
        with patch.dict(os.environ, AITER_PREFILL_IOD="1"):
            msg = runner._reload_refusal()
            self.assertIsNotNone(msg)
            self.assertIn("AITER_PREFILL_IOD", msg)


if __name__ == "__main__":
    unittest.main()
