from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class CameraBatch:
    cameras: Sequence[Any]
    nearest_cameras: Sequence[Any]


@dataclass(frozen=True)
class StepLossResult:
    total: Any
    per_camera: Sequence[Any]

