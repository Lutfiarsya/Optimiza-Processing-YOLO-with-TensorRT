"""Modul bersama: definisi eksperimen, wrapper Detector, dan data produk."""
from __future__ import annotations

import json
import time
from pathlib import Path

# Skenario eksperimen sesuai proposal (Bab 3.6)
EXPERIMENTS = {
    "E0": dict(runtime="pytorch",  precision="fp32", batch=1, desc="Baseline PyTorch"),
    "E1": dict(runtime="tensorrt", precision="fp32", batch=1, desc="TensorRT FP32"),
    "E2": dict(runtime="tensorrt", precision="fp16", batch=1, desc="TensorRT FP16"),
    "E3": dict(runtime="tensorrt", precision="fp16", batch=2, desc="TensorRT FP16 batch 2"),
    "E4": dict(runtime="tensorrt", precision="fp16", batch=4, desc="TensorRT FP16 batch 4"),
    "E5": dict(runtime="tensorrt", precision="fp16", batch=8, desc="TensorRT FP16 batch 8"),
}


def engine_path(engine_dir, precision: str, batch: int, stem: str = "best") -> Path:
    return Path(engine_dir) / f"{stem}_{precision}_b{batch}.engine"


def weights_for(cfg: dict, pt_path, engine_dir) -> Path:
    if cfg["runtime"] == "pytorch":
        return Path(pt_path)
    return engine_path(engine_dir, cfg["precision"], cfg["batch"])


class Detector:
    """Pembungkus YOLO (PyTorch .pt atau TensorRT .engine) dengan dukungan batch.

    Engine TensorRT diekspor dengan batch statis. Jika frame yang tersedia kurang
    dari batch (mis. timeout buffer), batch di-padding dengan frame terakhir dan
    hasil padding dibuang.
    """

    def __init__(self, weights, batch: int = 1, imgsz: int = 640, conf: float = 0.5,
                 iou: float = 0.7, device: int = 0):
        from ultralytics import YOLO

        self.weights = str(weights)
        self.is_trt = self.weights.endswith(".engine")
        self.batch = batch
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device

        t0 = time.perf_counter()
        self.model = YOLO(self.weights, task="detect")
        self.load_time_s = time.perf_counter() - t0
        self.names = self.model.names

    def infer(self, frames: list):
        """Return (results, timing). timing dalam ms, per batch."""
        n = len(frames)
        if self.is_trt:
            if n > self.batch:
                raise ValueError(f"{n} frame > batch engine ({self.batch})")
            if n < self.batch:
                frames = frames + [frames[-1]] * (self.batch - n)
        total = len(frames)

        t0 = time.perf_counter()
        results = self.model.predict(
            frames, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
            device=self.device, half=False, verbose=False,
        )
        wall_ms = (time.perf_counter() - t0) * 1000

        sp = results[0].speed  # ms per gambar -> kali jumlah gambar = per batch
        timing = dict(
            wall_ms=wall_ms,
            pre_ms=sp["preprocess"] * total,
            infer_ms=sp["inference"] * total,
            post_ms=sp["postprocess"] * total,
            n_real=n,
            n_total=total,
        )
        return results[:n], timing

    def warmup(self, iters: int = 10):
        import numpy as np
        dummy = [np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)] * self.batch
        for _ in range(iters):
            self.infer(list(dummy))


def parse_detections(result, names) -> list[dict]:
    b = result.boxes
    if b is None or len(b) == 0:
        return []
    xyxy = b.xyxy.cpu().numpy().astype(int)
    conf = b.conf.cpu().numpy()
    cls = b.cls.cpu().numpy().astype(int)
    return [
        dict(box=xyxy[i].tolist(), conf=float(conf[i]), cls=int(cls[i]), name=names[int(cls[i])])
        for i in range(len(cls))
    ]


def load_products(path, names: dict, default_price: int = 10000) -> dict:
    """Muat products.json; kelas yang belum ada otomatis ditambahkan (harga default)."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    changed = False
    for _, cname in names.items():
        if cname not in data:
            data[cname] = {"name": cname, "price": default_price}
            changed = True
    if changed:
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[products] {p} diperbarui -- EDIT nama & harga produk sesuai kebutuhan.")
    return data