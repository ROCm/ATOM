# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`python .github/scripts/atomesh/observability/doctor analyze <run dir>`."""

import sys
from pathlib import Path

if not __package__:
    # Run as a directory: make the package importable under its own name.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from doctor.cli import main
else:
    from .cli import main

sys.exit(main())
