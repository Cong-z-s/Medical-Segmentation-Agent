"""Registry of lesion segmentation tasks and extensible backend protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .schemas import LesionTaskSpec, Modality, SegmentationRequest, SegmentationResult

# Built-in open CT lesion segmentation tasks provided by TotalSegmentator 2.18.0
BUILTIN_TOTALSEG_LESION_SPECS: dict[str, LesionTaskSpec] = {
    "lung_nodules": LesionTaskSpec(
        task="lung_nodules",
        modality="CT",
        backend="totalsegmentator",
        description="CT 肺结节分割（包含辅助肺实质标签 lung 与主病灶标签 lung_nodules）。",
        labels={1: "lung", 2: "lung_nodules"},
        primary_lesion_labels=("lung_nodules",),
        auxiliary_labels=("lung",),
    ),
    "liver_lesions": LesionTaskSpec(
        task="liver_lesions",
        modality="CT",
        backend="totalsegmentator",
        description="CT 肝脏病灶分割（TotalSegmentator 预训练基线，不区分良恶性或病理亚型）。",
        labels={1: "liver_lesions"},
        primary_lesion_labels=("liver_lesions",),
    ),
    "kidney_cysts": LesionTaskSpec(
        task="kidney_cysts",
        modality="CT",
        backend="totalsegmentator",
        description="CT 肾囊肿分割（区分左肾囊肿与右肾囊肿）。",
        labels={1: "kidney_cyst_left", 2: "kidney_cyst_right"},
        primary_lesion_labels=("kidney_cyst_left", "kidney_cyst_right"),
    ),
    "cerebral_bleed": LesionTaskSpec(
        task="cerebral_bleed",
        modality="CT",
        backend="totalsegmentator",
        description="CT 颅内出血（脑出血）病灶分割。",
        labels={1: "intracerebral_hemorrhage"},
        primary_lesion_labels=("intracerebral_hemorrhage",),
    ),
    "pleural_pericard_effusion": LesionTaskSpec(
        task="pleural_pericard_effusion",
        modality="CT",
        backend="totalsegmentator",
        description="CT 胸腔积液与心包积液分割。",
        labels={1: "lung_pleural", 2: "pleural_effusion", 3: "pericardial_effusion"},
        primary_lesion_labels=("pleural_effusion", "pericardial_effusion"),
        auxiliary_labels=("lung_pleural",),
    ),
}


class BaseLesionBackend(ABC):
    """Abstract base class for plugging in TotalSegmentator or custom lesion models."""

    name: str

    @abstractmethod
    def supported_tasks(self) -> dict[str, LesionTaskSpec]:
        """Return mapping from task name to LesionTaskSpec."""

    @abstractmethod
    def check_weights(self, task: str) -> dict[str, Any]:
        """Return weight readiness information for a task."""

    @abstractmethod
    def prepare_weights(self, task: str) -> dict[str, Any]:
        """Download or verify required model weights for a task."""

    @abstractmethod
    def run(self, request: SegmentationRequest) -> SegmentationResult:
        """Execute segmentation and return structured measurements and mask paths."""


class LesionTaskRegistry:
    """Manages all registered lesion segmentation tasks and their backend instances."""

    def __init__(self) -> None:
        self._tasks: dict[str, tuple[LesionTaskSpec, BaseLesionBackend]] = {}

    def register_backend(self, backend: BaseLesionBackend, *, overwrite: bool = False) -> None:
        for task_name, spec in backend.supported_tasks().items():
            if task_name in self._tasks and not overwrite:
                raise ValueError(f"Lesion task '{task_name}' is already registered.")
            self._tasks[task_name] = (spec, backend)

    def get(self, task: str) -> tuple[LesionTaskSpec, BaseLesionBackend]:
        if task not in self._tasks:
            available = ", ".join(sorted(self._tasks))
            raise KeyError(f"Unsupported lesion task '{task}'. Available tasks: {available}")
        return self._tasks[task]

    def list_specs(self, modality: Modality | None = None) -> list[LesionTaskSpec]:
        specs = [spec for spec, _ in self._tasks.values()]
        if modality is not None:
            specs = [spec for spec in specs if spec.modality == modality]
        return sorted(specs, key=lambda item: (item.modality, item.task))

    def task_names(self, modality: Modality | None = None) -> list[str]:
        return [spec.task for spec in self.list_specs(modality=modality)]


def resolve_totalseg_weights_root(root: str | Path | None = None) -> Path:
    """Locate TotalSegmentator's local nnUNet results directory without importing torch."""
    import os

    if root is not None:
        return Path(root).expanduser().resolve()
    if "TOTALSEG_WEIGHTS_PATH" in os.environ:
        return Path(os.environ["TOTALSEG_WEIGHTS_PATH"]).expanduser().resolve()
    home = Path(os.environ.get("TOTALSEG_HOME_DIR", str(Path.home() / ".totalsegmentator")))
    return (home / "nnunet" / "results").expanduser().resolve()
