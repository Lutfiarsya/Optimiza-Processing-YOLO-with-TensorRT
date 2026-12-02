"""Ekspor best.pt -> TensorRT engine untuk konfigurasi E1..E5.

Contoh:
    python export_trt.py --pt best.pt --engine-dir engines
    python export_trt.py --pt best.pt --batches 1 2 4 --imgsz 640
"""
import argparse
import shutil
from pathlib import Path

from common import engine_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default="best.pt")
    ap.add_argument("--engine-dir", default="engines")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8],
                    help="batch size FP16 selain batch 1")
    ap.add_argument("--device", type=int, default=0, help="device untuk export (0=GPU0, 1=GPU1, dst)")
    args = ap.parse_args()

    from ultralytics import YOLO

    Path(args.engine_dir).mkdir(parents=True, exist_ok=True)
    # (precision, batch): FP32 b1, FP16 b1, lalu FP16 untuk batch lain
    plan = [("fp32", 1), ("fp16", 1)] + [("fp16", b) for b in args.batches]

    for precision, batch in plan:
        dst = engine_path(args.engine_dir, precision, batch, stem=Path(args.pt).stem)
        if dst.exists():
            print(f"[skip] {dst} sudah ada")
            continue
        print(f"\n=== Export {precision.upper()} batch={batch} ===")
        model = YOLO(args.pt)  # instance baru tiap export
        out = model.export(
            format="engine",
            half=(precision == "fp16"),
            batch=batch,
            imgsz=args.imgsz,
            device=args.device,
            dynamic=False,
            simplify=True,
        )
        shutil.move(str(out), str(dst))
        print(f"[ok] {dst}  ({dst.stat().st_size / 2**20:.1f} MB)")

    print("\nSelesai. Engine tersimpan di:", args.engine_dir)


if __name__ == "__main__":
    main()