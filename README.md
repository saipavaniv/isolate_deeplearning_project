# Petri-dish AI: colony counting and Kirby-Bauer zone reading

Everything runs on your laptop CPU (no NVIDIA GPU needed). Run the commands **in order** in **Command Prompt (cmd)**.
Each step writes its log and results into `runs\`. When training is finished, send me the files listed at the end.

## 0. One-time setup (about 10 min, downloads about 1.5 GB)

PyTorch needs **Python 3.12** (3.15 is too new for it). Install 3.12 from https://www.python.org/downloads/release/python-3128/
(Windows installer 64-bit; tick "Add python.exe to PATH" is optional — we use the `py` launcher).

```bat
cd /d C:\Pavanii\01_CS_projects\6_deepLearning_petri
rmdir /s /q .venv
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python ml\sysinfo.py
```
(If `rmdir` says the folder does not exist, that's fine.) From now on, every new cmd window first needs:
```bat
cd /d C:\Pavanii\01_CS_projects\6_deepLearning_petri
.venv\Scripts\activate
```

## 1. Kirby-Bauer ground truth from the scanner screenshots (about 5-10 min)
```bat
python ml\kb_build_gt.py
```
Ends with e.g. `plates 225 ... overlay vs table mm: MAE ...` and `plates whose Word table matches the photo: N / 225`.
(Some Word tables in the dataset belong to a different plate than the photo; the scanner overlay is used as the truth.)

## 2. Colony dataset (about 3-5 min)
```bat
python ml\colony_prepare.py
```
Prints the train / val / test split. Photos of the same physical plate are kept in the same split.

## 3. Train the colony detector (long: 4 hours; keep the laptop plugged in)
```bat
python ml\colony_train.py 4
```
`4` = hours. 3 is OK, more is better. The laptop will not sleep while it runs. Output: `runs\colony_det\weights\best.pt`.

## 4. Train the zone segmentation network (about 1.5-3 hours)
```bat
python ml\kb_seg_train.py 40
```
`40` = epochs. Prints `zone-IoU` every epoch (higher is better, 0.85+ is good). Output: `runs\kb_seg\best.pt`.
Steps 3 and 4 can run in two cmd windows at the same time, but each gets slower; one after the other is cleaner.

## 5. Evaluate (about 15 min total)
```bat
python ml\colony_eval.py
python ml\kb_eval.py
```
- `runs\colony_eval\metrics.json`: counting error on **test plates the model never saw** (MAE, % within 5/10 %).
- `runs\kb_eval\metrics.json`: zone-diameter error in mm on held-out plates, and S/I/R agreement with the scanner.

## Send back to me
- `runs\colony_eval\metrics.json`, `runs\kb_eval\metrics.json`
- the last ~30 lines of the training output windows (or screenshots)
- (the folder stays on your laptop; I read it from there)

Then I build the website on top of `runs\colony_det\weights\best.pt` and `runs\kb_seg\best.pt`.

## What each file does
| file | purpose |
|---|---|
| `ml\kb_extract_gt.py`, `ml\kb_build_gt.py` | recover disk centres, zone circles and S/I/R colour from SIRscan screenshots |
| `ml\kb_seg_train.py` | U-Net (ResNet-18 encoder): lawn / inhibition zone / disk, heavy colour augmentation for phone photos |
| `ml\kb_measure.py` | plate + disks + 6 mm self-calibration + radial step fit over 360 rays; inner (clear) and outer (full growth) edges; zones cut by the rim -> "≥ X mm", overlapping zones -> fitted on the free arc |
| `ml\kb_eval.py` | train/test split by plate, linear calibration on train plates, scores test plates |
| `ml\colony_prepare.py`, `ml\colony_train.py` | tiled YOLO11 detector, single class "colony" |
| `ml\colony_count.py` | plate mask, tiling, 8 consensus passes (stops early when they agree), fusion, Poisson CI, quadrants, chi-square evenness, 30-300 rule, CFU/mL |
| `ml\colony_eval.py` | tunes the confidence threshold on val plates, scores test plates + AGAR out-of-domain samples |

## The app: Isolate
Double-click **START_APP.bat** (or run `python -m uvicorn app.server:app --host 0.0.0.0 --port 8000` with the venv active).
The browser opens at http://localhost:8000. Keep the black window open while you use the app.

- **Phone:** open the address the window prints (same Wi-Fi). The camera button opens the phone camera.
- **Every photo** is stored in `data\collected\` with the model's answer. Plates you **verify** in the app
  ("Review and correct", then "Save verified ...") become training examples.
- **Retrain on your verified plates** (needs at least 5 of a kind):
  ```bat
  python ml\finetune_collected.py colony 1
  python ml\finetune_collected.py zones 12
  ```
  The new model replaces the old one only if it is at least as good on the original test plates and on your
  held-out plates; the old one is kept in `runs\backup\`. Restart the app afterwards.


## Security

On by default, no setup needed on your laptop:

| Protection | What it stops |
|---|---|
| Rate limits per IP (Redis if `REDIS_URL` is set, otherwise in memory) | Flooding uploads or the API, brute-forcing the admin key |
| Upload checks: 25 MB cap read in chunks, real image signature, pixel cap, `verify()` | Huge files, disguised files (`.exe` renamed `.jpg`), decompression bombs, corrupt images |
| Queue cap per IP and in total | One client blocking the analysis worker |
| Strict input validation and ID checks | Path traversal (`../`), oversized or malformed JSON |
| Security headers (CSP, frame blocking, nosniff, no-referrer, permissions, HSTS on HTTPS) | Cross-site scripting, clickjacking, MIME sniffing |
| Same-origin check on every POST and DELETE | Cross-site request forgery |
| Admin key for Training data (view, remove, export, train) | Strangers seeing or deleting your plates. Without a key, only this laptop is allowed. |
| No API explorer (`/docs`), no stack traces sent to other machines, audit log in `data/security.log` | Information leaks. Refusals are recorded for review. |
| Removed photos are moved to `data/removed/`, never deleted | Accidental loss |

## Deploy (server or cloud VM)

1. Copy the project to the server, including `runs/` with the trained models.
2. `cp .env.example .env` and set `ISOLATE_ADMIN_TOKEN` and `ISOLATE_ALLOWED_HOSTS`.
3. `sudo chown -R 10001 data runs` (the app runs as user 10001), then `docker compose up -d --build`: starts the app and Redis. Redis is not exposed to the internet.
4. Put HTTPS in front (Caddy: `isolate.example.edu { reverse_proxy localhost:8000 }`). The phone camera needs HTTPS.

The container runs as a non-root user with a read-only file system. Only `data/` (photos and confirmations) is writable and kept between updates.
