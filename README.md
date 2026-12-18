# Ball Object Detection (YOLO11n + ONNX Runtime Web)

A browser-first computer vision web app that runs three single-class **YOLO11n** ball detectors (**Basketball**, **Tennis Ball**, and **Golf Ball**) client-side via **ONNX Runtime Web**, paired with a lightweight Node.js/Vercel host and **Supabase** for auth and run history.

* **Live Demo:** https://ball-object-detection.vercel.app/
* **Repository:** https://github.com/m1kikim/Ball-object-detection
* **Author:** Rzeznick Miki Y. Macrohon

## Why Browser Inference

Sending every uploaded frame or webcam tick to a GPU backend adds latency, infra cost, and privacy overhead. This project exports each detector to a static `640x640` ONNX graph (`10.17 MB` each) so inference happens locally in WebAssembly, while Supabase only stores lightweight metadata and run history for signed-in users.

* **Local ONNX execution:** Models are served from `/models/*.onnx` with immutable caching headers and run through ONNX Runtime Web.
* **Minimal server surface:** Node.js (`v24.10.0`) handles local serving (`site/local.cjs`) and a simple health route (`site/api/health.js` at `/api/health`).
* **Auth & scoped history:** Supabase Auth protects `public.detection_runs` with Row Level Security (`SELECT`/`INSERT` scoped to the owner), while `public.models` exposes read-only benchmark metrics.

## Datasets & Splits

Each detector was trained on its own single-class split (`train` / `valid` / `test`). Group-split leakage on `model_golf` was cleaned up before final training so related frames stay together.

| Model ID | Target Class | Total Images | Train | Valid | Test |
| ----- | ----- | ----- | ----- | ----- | ----- |
| `model_basketball` | `basketball` | 419 | 293 | 63 | 63 |
| `model_tennis` | `tennis_ball` | 939 | 658 | 191 | 90 |
| `model_golf` | `golf_ball` | 2,573 | 1,801 | 515 | 257 |

## Benchmarks & Exports

Evaluated from `best.pt` checkpoints on held-out test splits (`imgsz=640`, `conf=0.001`, `iou=0.6`, `workers=0` on Windows) and exported to `site/public/models/` (`format="onnx"`, `imgsz=640`, `dynamic=False`, `simplify=True`, `nms=False`).

| Model ID | ONNX Artifact | Size | Precision | Recall | F1 Score | mAP50 | mAP50-95 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| `model_basketball` | `model_basketball.onnx` | 10.17 MB | 0.9667 | 0.9485 | 0.9575 | 0.9879 | 0.9328 |
| `model_tennis` | `model_tennis.onnx` | 10.17 MB | 0.9183 | 0.7885 | 0.8485 | 0.8690 | 0.5166 |
| `model_golf` | `model_golf.onnx` | 10.17 MB | 0.9078 | 0.7556 | 0.8248 | 0.8213 | 0.5648 |

> `model_golf_v1` early-stopped at epoch 25 after peaking early (validation `mAP50-95` `0.561`), and held-out test evaluation held up at `0.5648`.

## Project Layout

```text
.
├── eval_and_export.py              # Test evaluation & ONNX export script
├── test_eval_summary.json          # Saved benchmark summary
└── site/
    ├── package.json
    ├── local.cjs                   # Local dev server (http://localhost:3000)
    ├── vercel.json                 # Routing & cache rules for /models/*
    ├── api/
    │   └── health.js                 # GET /api/health
    ├── supabase/
    │   └── schema.sql                # Tables, RLS policies, and grants
    └── public/
        ├── index.html
        ├── style.css
        ├── config.js                 # Publishable Supabase client config
        ├── app.js                    # ONNX Runtime Web pipeline, UI & auth
        └── models/
            ├── model_basketball.onnx
            ├── model_tennis.onnx
            └── model_golf.onnx
```

## Quick Start

### Training & Export Stack

* Windows, conda env `balllab` (`C:\ball-detector`)
* Python 3.12, PyTorch `2.16.0+cu132`, CUDA 13.5, Ultralytics `8.4.247` (RTX 3050, 4 GiB VRAM)

### Database Setup

Apply `site/supabase/schema.sql` in Supabase SQL Editor, then verify PostgREST grants and reload the schema cache:

```sql
grant usage on schema public to anon, authenticated;
grant select on table public.models to anon, authenticated;
grant select, insert on table public.detection_runs to authenticated;
notify pgrst, 'reload schema';
```

### Run Locally

```bash
cd site
npm install
npm start
```

Open `http://localhost:3000` and check `/api/health` for `200 OK`.

## Current Status & Roadmap

* **Working now:** Model switching, benchmark cards, confidence/IoU sliders, image upload, webcam detection, box/count overlays, zero-detection state, inference timing (`ms`), Supabase Auth, and saved run history.
* **Planned next:** Multi-image batch runs, history search/filters, session charts, annotated image export, CSV/PDF reports, and an in-app feedback drawer.
* **Tradeoffs:** Small, distant, or motion-blurred balls (especially golf balls) still drop recall, and WASM throughput depends on client hardware.
