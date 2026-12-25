"""PAVE artifact runtime (branch PAVE_AE).

The control plane reuses the simulator's decision code unchanged (vendored under ``_vendor``: ``pave_sim`` and
``pave_ilp`` from the simulator commit that produced the OSDI'27 results). ``LiveEngine`` drives that code with
events from a backend: ``backends.mock`` reproduces the simulator's profile timing (used to check that the live
control plane makes the same decisions as the simulator), and the real backend runs SGLang PE workers and
diffusion stage workers on GPUs.

See README.md in this folder for how to run it.
"""
from __future__ import annotations

import os
import sys

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
VENDOR_DIR = os.path.join(PACKAGE_DIR, "_vendor")
ASSETS_DIR = os.path.join(PACKAGE_DIR, "assets")
INPUTS_DIR = os.path.join(ASSETS_DIR, "inputs")
REQUESTS_DIR = os.path.join(ASSETS_DIR, "requests")

if VENDOR_DIR not in sys.path:
    sys.path.insert(0, VENDOR_DIR)
