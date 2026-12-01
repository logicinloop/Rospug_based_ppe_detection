
from pathlib import Path
import sys
import gc
import traceback

import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = Path(r"E:\Sem 7\RP\ROSPug")
DROWSY = ROOT / "drowsiness"
PPE = ROOT / "mask_and_gloves"

DEVICE = torch.device("cpu")


def test_drowsiness():
    print("\n=== DROWSINESS MODEL ===")

    sys.path.insert(0, str(DROWSY))

    from src.stream import DrowsinessDetector
    from src.live_features import build_landmarker

    detector = DrowsinessDetector(
        DROWSY / "artifacts" / "best_model.pt",
        DROWSY / "artifacts" / "norm_stats.npz",
        device="cpu",
    )

    print("PASS: Drowsiness CNN loaded")
    print("Window size:", detector.window_size)
    print("Inference stride:", detector.infer_stride)

    landmarker = build_landmarker(
        DROWSY / "face_landmarker.task"
    )
    print("PASS: MediaPipe face landmarker loaded")

    landmarker.close()
    del detector, landmarker
    gc.collect()


def test_ppe_checkpoint(path):
    print(f"\n=== PPE CHECKPOINT: {path.name} ===")

    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )

    required = ["classes", "min_size", "max_size", "model"]
    missing = [key for key in required if key not in checkpoint]

    if missing:
        raise ValueError(
            f"Checkpoint is missing keys: {missing}"
        )

    classes = checkpoint["classes"]

    model = fasterrcnn_resnet50_fpn_v2(
        weights=None,
        weights_backbone=None,
        min_size=checkpoint["min_size"],
        max_size=checkpoint["max_size"],
    )

    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features,
        len(classes) + 1,
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    print("PASS: Checkpoint loaded into Faster R-CNN")
    print("Classes:", classes)
    print("Image min/max:", checkpoint["min_size"],
          checkpoint["max_size"])

    del model, checkpoint
    gc.collect()


def run_test(name, function):
    try:
        function()
        print(f"\nRESULT: {name} PASSED")
        return True
    except Exception:
        print(f"\nRESULT: {name} FAILED")
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("Python:", sys.version)
    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)

    results = []

    results.append(
        run_test("Drowsiness and face landmark assets",
                 test_drowsiness)
    )

    for filename in ["best_model.pth", "best_model_v2.pth"]:
        path = PPE / filename
        if not path.is_file():
            print(f"\nMISSING CHECKPOINT: {path}")
            results.append(False)
            continue

        results.append(
            run_test(filename, lambda p=path: test_ppe_checkpoint(p))
        )

    print("\n" + "=" * 50)
    print("FINAL SUMMARY")
    print("=" * 50)
    print(f"Passed: {sum(results)}/{len(results)}")

    if all(results):
        print("All model-loading tests passed.")
    else:
        print("At least one test failed. Review the error above.")
