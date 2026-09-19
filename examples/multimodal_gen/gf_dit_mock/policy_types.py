"""CPU-only task protocol for the extracted GF-DiT planning methods."""

from dataclasses import dataclass, field
from enum import Enum


class TaskKind(str, Enum):
    TEXT_ENCODE = "text_encode"
    DIT_PREPARE = "dit_prepare"
    TIMESTEP_PREPARE = "timestep_prepare"
    DIT_STEP_CHUNK = "dit_step_chunk"
    VAE_DECODE = "vae_decode"
    FINALIZE = "finalize"


class TaskStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    DISPATCHED = "dispatched"
    FINISHED = "finished"


@dataclass(frozen=True)
class ParallelSpec:
    tp: int = 1
    sp: int = 1
    cfg: int = 1


@dataclass(frozen=True)
class StepRange:
    start: int
    end: int


@dataclass
class InferenceTask:
    task_id: str
    request_id: str
    kind: TaskKind
    step_range: StepRange | None = None
    status: TaskStatus = TaskStatus.PENDING
    group_id: str | None = None
    payload: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RequestMeta:
    deadline_ms: float
    priority: int
    arrival_ms: float
    order: int
    latent_seq_len: int
    voxels: int
    text_seq_len: int = 0
    num_steps: int = 50
    chunk_steps: int = 1


@dataclass(frozen=True)
class ExecutionGroup:
    group_id: str
    ranks: tuple[int, ...]


class Topology:
    def __init__(self):
        self.groups = {}

    def get_group(self, group_id):
        return self.groups[group_id]
