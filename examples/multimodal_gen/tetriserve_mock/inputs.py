"""Minimal input metadata used by the extracted scheduling code."""

from dataclasses import dataclass


@dataclass
class InputConfig:
    height: int
    width: int
    num_inference_steps: int
    batch_size: int = 1
