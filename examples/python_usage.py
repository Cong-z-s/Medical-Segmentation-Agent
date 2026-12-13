"""Copy-pasteable Python usage example for Agent integrators."""

from __future__ import annotations

import json
from vision import LesionAgentInterface, LesionSegmentationModel


def main() -> None:
    # 1. Initialize fixed liver-v1 CT model (no TotalSegmentator dependency required)
    model = LesionSegmentationModel()
    iface = LesionAgentInterface(model)

    # 2. Query capabilities & verify model weights are ready
    caps = iface.dispatch("list_lesion_capabilities", {"modality": "CT"})
    print("=== Capabilities ===")
    print(json.dumps(caps, indent=2, ensure_ascii=False))

    # 3. Pre-flight check on a 3D CT NIfTI image
    ct_path = "Model/data/Task03_Liver/imagesTr/liver_77.nii.gz"
    val = iface.dispatch("validate_ct_image", {"input_path": ct_path})
    print("\n=== Input Validation ===")
    print(json.dumps(val, indent=2, ensure_ascii=False))
    if not val["ok"]:
        raise SystemExit(f"Invalid CT input: {val['error_code']} - {val['error']}")

    # 4. Run segmentation with caller-supplied task_id for traceability
    resp = iface.dispatch(
        "segment_lesion",
        {
            "input_path": ct_path,
            "task": "liver_tumor_nnunet",
            "output_dir": "outputs/demo_liver_77",
            "targets": ["liver", "cancer"],
            "device": "auto",  # auto / gpu / cpu
            "fast": False,     # False = standard with mirroring TTA; True = faster without mirroring
            "task_id": "agent-task-20261210-001",
        },
    )
    print("\n=== Segmentation Result ===")
    print(json.dumps(resp, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
