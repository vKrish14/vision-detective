"""Environment and model smoke check: python -m vision_detective.setup_check"""
import importlib
import sys

REQUIRED = ["streamlit", "torch", "torchvision", "PIL", "cv2", "numpy", "requests", "pyarrow", "matplotlib", "pytest"]


def main():
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    missing = []
    for name in REQUIRED:
        try:
            mod = importlib.import_module(name)
            print(f"OK {name}: {getattr(mod, '__version__', 'available')}")
        except Exception as exc:
            missing.append(name)
            print(f"FAIL {name}: {exc}")
    if missing:
        return 1
    from torchvision.models import mobilenet_v3_small
    import torch
    model = mobilenet_v3_small(weights=None).eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 224, 224))
    print(f"MobileNetV3 Small forward pass: {tuple(output.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
