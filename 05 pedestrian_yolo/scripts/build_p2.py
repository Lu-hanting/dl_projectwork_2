"""Build and check the four-scale YOLO11s initializer for CityPersons."""
import argparse
import tempfile
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolo11s-citypersons-p2.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/yolo11s.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "weights/yolo11s-citypersons-p2-init.pt")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Missing source weights: {args.weights}")
    if args.output.resolve() == args.weights.resolve():
        parser.error("--output must differ from --weights")

    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    source = YOLO(str(args.weights)).model
    p2 = YOLO(str(CONFIG))
    old, new = source.model, p2.model.model
    if source.stride.tolist() != [8, 16, 32] or old[-1].f != [16, 19, 22]:
        raise ValueError("Expected the original YOLO11s P3/P4/P5 detector")

    # The backbone and neck up to layer 22 are identical. After introducing P2,
    # Detect branch 0 is new: P3, P4 and P5 now occupy slots 1, 2 and 3.
    new[:23].load_state_dict(old[:-1].state_dict(), strict=True)
    for branch_name in ("cv2", "cv3"):
        old_branches = getattr(old[-1], branch_name)
        new_branches = getattr(new[-1], branch_name)
        for scale, old_branch in enumerate(old_branches, start=1):
            new_branches[scale].load_state_dict(old_branch.state_dict(), strict=True)
    new[-1].dfl.load_state_dict(old[-1].dfl.state_dict(), strict=True)
    p2.model.names = source.names.copy()

    # Inspect the actual Detect inputs before saving the COCO initializer.
    grids = []
    def capture_grids(module, inputs):
        grids.extend(tuple(t.shape[-2:]) for t in inputs[0])

    hook = new[-1].register_forward_pre_hook(capture_grids)
    try:
        with torch.inference_mode():
            p2.model.eval()(torch.zeros(1, 3, 640, 640))
    finally:
        hook.remove()
    strides = p2.model.stride.tolist()
    if strides != [4, 8, 16, 32] or grids != [(160, 160), (80, 80), (40, 40), (20, 20)]:
        raise RuntimeError(f"Unexpected Detect strides {strides} or feature maps {grids}")
    print(f"Detect strides: {list(map(int, strides))}; feature maps at 640: {grids}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        checkpoint = Path(temp) / args.output.name
        p2.save(str(checkpoint))
        checkpoint.replace(args.output)
    print(f"Saved COCO initializer: {args.output}")


if __name__ == "__main__":
    main()
