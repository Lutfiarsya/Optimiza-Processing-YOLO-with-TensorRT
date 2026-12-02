"""Aplikasi Retail Checkout berbasis YOLO (mode baseline PyTorch vs optimized TensorRT).

Kontrol keyboard (fokus di jendela video):
    c  : konfirmasi -> tambahkan hasil deteksi frame saat ini ke keranjang
    u  : undo konfirmasi terakhir
    r  : kosongkan keranjang
    p  : checkout (simulasi bayar), simpan struk ke folder receipts/
    m  : ganti mode baseline <-> optimized
    q  : keluar

Contoh:
    python app.py --pt best.pt --engine engines/best_fp16_b4.engine --batch 4 --source 0
    python app.py --pt best.pt --engine engines/best_fp16_b1.engine --source demo.mp4
"""
import argparse
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from common import Detector, load_products, parse_detections

PANEL_W = 400
GREEN, WHITE, GRAY, YELLOW = (80, 200, 80), (255, 255, 255), (170, 170, 170), (0, 220, 255)


def rupiah(v) -> str:
    return "Rp" + f"{v:,.0f}".replace(",", ".")


def put(img, text, org, scale=0.55, color=WHITE, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_detections(frame, dets, products):
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
        label = f'{products[d["name"]]["name"]} {d["conf"]:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), GREEN, -1)
        put(frame, label, (x1 + 3, max(th, y1 - 5)), 0.5, (0, 0, 0))


def render_panel(h, state, cart, products):
    p = np.full((h, PANEL_W, 3), 30, np.uint8)
    y = 28
    put(p, "RETAIL CHECKOUT", (12, y), 0.7, YELLOW, 2); y += 30
    put(p, f'Mode : {state["mode"].upper()}  ({state["engine_name"]})', (12, y), 0.5, GRAY); y += 22
    put(p, f'Batch: {state["batch"]}', (12, y), 0.5, GRAY); y += 22
    put(p, f'FPS: {state["fps"]:.1f}   Infer: {state["infer_ms"]:.1f} ms', (12, y), 0.5, WHITE); y += 22
    put(p, f'End-to-end latency: {state["e2e_ms"]:.1f} ms', (12, y), 0.5, WHITE); y += 22
    put(p, f'Terdeteksi sekarang: {state["n_dets"]} produk', (12, y), 0.5, GREEN); y += 14
    cv2.line(p, (10, y), (PANEL_W - 10, y), GRAY, 1); y += 24

    put(p, "KERANJANG", (12, y), 0.6, YELLOW, 1); y += 24
    total = 0
    for cname, qty in cart.items():
        pr = products[cname]
        sub = pr["price"] * qty
        total += sub
        put(p, f'{pr["name"][:22]}', (12, y), 0.5); y += 18
        put(p, f'  {qty} x {rupiah(pr["price"])} = {rupiah(sub)}', (12, y), 0.48, GRAY); y += 22
        if y > h - 110:
            put(p, "...", (12, y), 0.5, GRAY); break
    if not cart:
        put(p, "(kosong)", (12, y), 0.5, GRAY)

    base = h - 80
    cv2.line(p, (10, base), (PANEL_W - 10, base), GRAY, 1)
    put(p, f"Jumlah barang: {sum(cart.values())}", (12, base + 22), 0.5)
    put(p, f"TOTAL: {rupiah(total)}", (12, base + 50), 0.7, YELLOW, 2)
    put(p, "[c]konfirm [u]undo [r]reset [p]bayar [m]mode [q]keluar", (8, h - 8), 0.38, GRAY)
    return p


def save_receipt(cart, products):
    Path("receipts").mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    lines = [f"STRUK RETAIL CHECKOUT  {ts}", "-" * 44]
    total = 0
    for cname, qty in cart.items():
        pr = products[cname]; sub = pr["price"] * qty; total += sub
        lines.append(f'{pr["name"][:20]:<20} {qty:>3} x {rupiah(pr["price"]):>10} = {rupiah(sub):>11}')
    lines += ["-" * 44, f"TOTAL: {rupiah(total)}", "(simulasi pembayaran)"]
    path = Path("receipts") / f"receipt_{ts}.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines)); print(f"[struk] {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default="best.pt", help="model PyTorch (mode baseline)")
    ap.add_argument("--engine", default=None, help="engine TensorRT (mode optimized)")
    ap.add_argument("--batch", type=int, default=1, help="HARUS sama dengan batch saat export engine")
    ap.add_argument("--source", default="0", help="indeks webcam atau path video")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--max-wait", type=float, default=0.1,
                    help="batas tunggu buffer (detik) sebelum batch diproses walau belum penuh")
    ap.add_argument("--products", default="products.json")
    args = ap.parse_args()

    # Muat detektor
    detectors = {}
    if Path(args.pt).exists():
        detectors["baseline"] = Detector(args.pt, batch=1, imgsz=args.imgsz, conf=args.conf)
    if args.engine and Path(args.engine).exists():
        detectors["optimized"] = Detector(args.engine, batch=args.batch, imgsz=args.imgsz, conf=args.conf)
    if not detectors:
        raise SystemExit("Tidak ada model ditemukan. Cek --pt / --engine.")
    for name, d in detectors.items():
        d.warmup(5); print(f"[model] {name}: {d.weights} (load {d.load_time_s:.2f}s)")

    mode = "optimized" if "optimized" in detectors else "baseline"
    products = load_products(args.products, next(iter(detectors.values())).names)

    src = int(args.source) if args.source.isdigit() else args.source
    is_file = not isinstance(src, int)
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    if not cap.isOpened():
        raise SystemExit(f"Gagal membuka sumber video: {args.source}")

    cart: Counter = Counter()
    history = []                      # untuk undo
    buf = []                          # [(frame, t_capture)]
    dets, n_done = [], deque(maxlen=30)
    state = dict(mode=mode, engine_name=Path(detectors[mode].weights).name, batch=detectors[mode].batch,
                 fps=0.0, infer_ms=0.0, e2e_ms=0.0, n_dets=0)
    win = "Retail Checkout"

    while True:
        ok, frame = cap.read()
        if not ok:
            if is_file:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
            break
        det = detectors[mode]
        now = time.perf_counter()
        buf.append((frame, now))

        if len(buf) >= det.batch or (now - buf[0][1]) >= args.max_wait:
            frames = [f for f, _ in buf]
            results, t = det.infer(frames)
            t_done = time.perf_counter()
            dets = parse_detections(results[-1], det.names)   # tampilkan hasil frame terbaru
            state.update(infer_ms=t["infer_ms"], n_dets=len(dets),
                         e2e_ms=(t_done - buf[0][1]) * 1000)  # dari frame tertua diterima
            n_done.append((t_done, len(frames)))
            if len(n_done) > 1:
                span = n_done[-1][0] - n_done[0][0]
                if span > 0:
                    state["fps"] = sum(n for _, n in list(n_done)[1:]) / span
            buf.clear()

        view = frame.copy()
        draw_detections(view, dets, products)
        panel = render_panel(view.shape[0], state, cart, products)
        cv2.imshow(win, np.hstack([view, panel]))

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("c") and dets:
            added = Counter(d["name"] for d in dets)
            cart.update(added); history.append(added)
            print("[cart] +", dict(added))
        elif k == ord("u") and history:
            cart.subtract(history.pop()); cart = +cart
        elif k == ord("r"):
            cart.clear(); history.clear()
        elif k == ord("p") and cart:
            save_receipt(cart, products); cart.clear(); history.clear()
        elif k == ord("m") and len(detectors) > 1:
            mode = "baseline" if mode == "optimized" else "optimized"
            buf.clear(); dets = []; n_done.clear()
            state.update(mode=mode, engine_name=Path(detectors[mode].weights).name,
                         batch=detectors[mode].batch, fps=0.0)
            print(f"[mode] {mode}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()