"""Benchmark E0-E5 (PyTorch vs TensorRT, FP32/FP16, batch 1/2/4/8).

Mengukur: latency (per batch & per citra), throughput, FPS, GPU util, VRAM, CPU util,
serta kualitas deteksi (precision, recall, mAP50) pada data yang sama.

Contoh:
    python benchmark.py --pt best.pt --engine-dir engines \
        --images dataset/images/test --data dataset/data.yaml
"""
import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import psutil

from common import EXPERIMENTS, Detector, weights_for


class ResourceSampler(threading.Thread):
    """Sampling GPU util, VRAM (pynvml) dan CPU util (psutil) di background."""

    def __init__(self, interval=0.05, gpu_index=0):
        super().__init__(daemon=True)
        self.interval = interval
        self._stop_evt = threading.Event()
        self.gpu, self.vram, self.cpu = [], [], []
        self.handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        except Exception as e:
            print(f"[warn] pynvml tidak tersedia ({e}); GPU util/VRAM tidak dicatat")

    def run(self):
        psutil.cpu_percent(None)
        while not self._stop_evt.is_set():
            if self.handle is not None:
                self.gpu.append(self.nvml.nvmlDeviceGetUtilizationRates(self.handle).gpu)
                self.vram.append(self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20)
            self.cpu.append(psutil.cpu_percent(None))
            time.sleep(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join()

    def summary(self):
        f = lambda a, fn: float(fn(a)) if a else float("nan")
        return dict(
            gpu_util_mean=f(self.gpu, np.mean), gpu_util_max=f(self.gpu, np.max),
            vram_max_mb=f(self.vram, np.max), cpu_util_mean=f(self.cpu, np.mean),
        )


def gpu_memory_now():
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
    except Exception:
        return float("nan")


def save_environment(out_dir: Path):
    env = {}
    try:
        import torch
        env.update(torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0),
                   vram_total_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
    except Exception:
        pass
    for mod in ("ultralytics", "tensorrt", "cv2"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        import pynvml
        pynvml.nvmlInit()
        env["driver"] = pynvml.nvmlSystemGetDriverVersion()
    except Exception:
        pass
    env.update(cpu=psutil.cpu_count(logical=False), cpu_threads=psutil.cpu_count(),
               ram_gb=round(psutil.virtual_memory().total / 2**30, 1))
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    print("[env]", env)


def load_images(folder, limit):
    paths = sorted(p for p in Path(folder).iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})[:limit]
    imgs = [cv2.imread(str(p)) for p in paths]
    imgs = [i for i in imgs if i is not None]
    if not imgs:
        raise SystemExit(f"Tidak ada gambar di {folder}")
    print(f"[data] {len(imgs)} gambar dimuat dari {folder}")
    return imgs


def make_batches(imgs, batch, iters):
    return [[imgs[(k * batch + j) % len(imgs)] for j in range(batch)] for k in range(iters)]


def bench_config(code, cfg, det, imgs, args):
    batches = make_batches(imgs, cfg["batch"], args.iters)
    det.warmup(args.warmup)
    rows = []
    for rep in range(1, args.repeats + 1):
        sampler = ResourceSampler()
        sampler.start()
        walls, infs, pres, posts = [], [], [], []
        t_start = time.perf_counter()
        for b in batches:
            _, t = det.infer(list(b))
            walls.append(t["wall_ms"]); infs.append(t["infer_ms"])
            pres.append(t["pre_ms"]); posts.append(t["post_ms"])
        total_s = time.perf_counter() - t_start
        sampler.stop()

        n_img = args.iters * cfg["batch"]
        rows.append(dict(
            config=code, repeat=rep, runtime=cfg["runtime"], precision=cfg["precision"],
            batch=cfg["batch"],
            infer_ms_batch=np.mean(infs), infer_ms_img=np.mean(infs) / cfg["batch"],
            pre_ms_batch=np.mean(pres), post_ms_batch=np.mean(posts),
            e2e_ms_batch=np.mean(walls), e2e_ms_img=np.mean(walls) / cfg["batch"],
            e2e_ms_batch_std=np.std(walls),
            e2e_ms_batch_min=np.min(walls), e2e_ms_batch_max=np.max(walls),
            throughput_ips=n_img / (np.sum(infs) / 1000),   # model saja
            fps_pipeline=n_img / total_s,                   # preprocess+infer+postprocess
            **sampler.summary(),
        ))
        print(f"  [{code}] rep {rep}: infer {rows[-1]['infer_ms_batch']:.2f} ms/batch | "
              f"{rows[-1]['throughput_ips']:.1f} img/s | pipeline {rows[-1]['fps_pipeline']:.1f} FPS")
    return rows


def evaluate_quality(weights, data, imgsz, batch, split):
    from ultralytics import YOLO
    m = YOLO(str(weights), task="detect")
    r = m.val(data=data, imgsz=imgsz, batch=batch, device=0, split=split,
              conf=0.001, plots=False, verbose=False)
    return dict(precision=r.box.mp * 100, recall=r.box.mr * 100,
                map50=r.box.map50 * 100, map50_95=r.box.map * 100)


def make_plots(summary: pd.DataFrame, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summary.sort_values("config")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(s["config"], s["throughput_ips"])
    ax.set_ylabel("Throughput (images/s)"); ax.set_title("Throughput per konfigurasi")
    fig.tight_layout(); fig.savefig(out_dir / "throughput_all.png", dpi=150); plt.close(fig)

    fp16 = s[(s.runtime == "tensorrt") & (s.precision == "fp16")].sort_values("batch")
    if len(fp16) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(fp16["batch"], fp16["throughput_ips"], marker="o")
        axes[0].set_xlabel("Batch size"); axes[0].set_ylabel("Throughput (images/s)")
        axes[0].set_title("Throughput vs batch (TensorRT FP16)")
        axes[1].plot(fp16["batch"], fp16["e2e_ms_batch"], marker="o", label="per batch")
        axes[1].plot(fp16["batch"], fp16["e2e_ms_img"], marker="s", label="per citra")
        axes[1].set_xlabel("Batch size"); axes[1].set_ylabel("Latency (ms)")
        axes[1].set_title("Latency vs batch (TensorRT FP16)"); axes[1].legend()
        for a in axes:
            a.set_xticks(fp16["batch"])
        fig.tight_layout(); fig.savefig(out_dir / "batch_tradeoff.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default="best.pt")
    ap.add_argument("--engine-dir", default="engines")
    ap.add_argument("--images", required=True, help="folder gambar uji (sama untuk semua konfigurasi)")
    ap.add_argument("--data", default=None, help="data.yaml untuk evaluasi mAP")
    ap.add_argument("--split", default="val", help="split pada data.yaml: val / test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iters", type=int, default=50, help="jumlah batch per repeat")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--max-images", type=int, default=200)
    ap.add_argument("--configs", nargs="+", default=list(EXPERIMENTS))
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    save_environment(out)
    imgs = load_images(args.images, args.max_images)

    all_rows, quality = [], {}
    for code in args.configs:
        cfg = EXPERIMENTS[code]
        w = weights_for(cfg, args.pt, args.engine_dir)
        if not w.exists():
            print(f"[skip] {code}: {w} tidak ditemukan"); continue
        print(f"\n=== {code}: {cfg['desc']} ({w.name}) ===")
        mem_before = gpu_memory_now()
        det = Detector(w, batch=cfg["batch"], imgsz=args.imgsz, conf=args.conf)
        rows = bench_config(code, cfg, det, imgs, args)
        for r in rows:
            r["load_time_s"] = det.load_time_s
            r["model_size_mb"] = w.stat().st_size / 2**20
            r["vram_delta_mb"] = r["vram_max_mb"] - mem_before
        all_rows += rows
        del det

        if args.data:
            try:
                quality[code] = evaluate_quality(w, args.data, args.imgsz, cfg["batch"], args.split)
                print(f"  [{code}] kualitas: " + ", ".join(f"{k}={v:.2f}" for k, v in quality[code].items()))
            except Exception as e:
                print(f"  [warn] evaluasi kualitas {code} gagal: {e}")

    if not all_rows:
        raise SystemExit("Tidak ada konfigurasi yang berhasil dijalankan.")

    runs = pd.DataFrame(all_rows)
    runs.to_csv(out / "benchmark_runs.csv", index=False)

    # Ringkasan: rata-rata & simpangan baku antar repeat
    meta = ["runtime", "precision", "batch"]
    metrics = [c for c in runs.columns if c not in meta + ["config", "repeat"]]
    g = runs.groupby("config")
    summary = g[metrics].mean()
    for m in ("infer_ms_batch", "e2e_ms_batch", "throughput_ips", "fps_pipeline"):
        summary[m + "_std"] = g[m].std()
    summary = summary.join(g[meta].first()).reset_index()

    base = summary[summary.config == "E0"]
    if len(base):
        b = base.iloc[0]
        summary["speedup_throughput"] = summary["throughput_ips"] / b["throughput_ips"]
        summary["speedup_latency_img"] = b["e2e_ms_img"] / summary["e2e_ms_img"]

    if quality:
        q = pd.DataFrame(quality).T.reset_index().rename(columns={"index": "config"})
        summary = summary.merge(q, on="config", how="left")

    summary.to_csv(out / "benchmark_summary.csv", index=False)
    make_plots(summary, out)

    show = ["config", "runtime", "precision", "batch", "infer_ms_batch", "e2e_ms_batch",
            "throughput_ips", "fps_pipeline", "gpu_util_mean", "vram_max_mb"]
    show += [c for c in ("speedup_throughput", "map50") if c in summary.columns]
    print("\n=== RINGKASAN ===")
    print(summary[show].round(2).to_string(index=False))
    print(f"\nHasil tersimpan di: {out.resolve()}")


if __name__ == "__main__":
    main()