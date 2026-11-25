"""Train the colony detector (YOLO11, CPU-friendly). `time` caps training in hours; the LR schedule
is fitted to that budget, so a fixed budget still finishes a full schedule."""
import os, sys, json
from ultralytics import YOLO
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path.insert(0, HERE)

if __name__ == '__main__':   # required on Windows: dataloader workers re-import this file
    import torch
    from _awake import keep_awake; keep_awake()
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
    model_name = sys.argv[2] if len(sys.argv) > 2 else 'yolo11n.pt'
    torch.set_num_threads(os.cpu_count() or 4)
    m = YOLO(model_name)
    m.train(data=f'{ROOT}/data/colony/colony.yaml', imgsz=640, epochs=300, time=hours, batch=16,
            device='cpu', workers=min(4, os.cpu_count() or 2), cache='ram',
            # colonies have no orientation -> flip invariance (small rotations only: big ones inflate boxes); strong colour jitter for agar types
            degrees=15, flipud=0.5, fliplr=0.5, scale=0.4, translate=0.1, mosaic=1.0, close_mosaic=10,
            hsv_h=0.08, hsv_s=0.7, hsv_v=0.45, max_det=1500, patience=0, seed=0, deterministic=False,
            project=f'{ROOT}/runs', name='colony_det', exist_ok=True, plots=True, verbose=True)
    print('TRAINING_DONE', flush=True)
