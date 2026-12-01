# Deploying Isolate (free, always on)

## Why this setup

| Option | Verdict |
|---|---|
| Vercel | Cannot run PyTorch models (serverless functions are far too small). |
| Render free | 512 MB RAM and 0.1 CPU. Isolate needs about 1.3 GB during an analysis, so it would be killed mid-analysis. The disk is also wiped on every restart. |
| Hugging Face Spaces | Docker apps now need a paid plan. |
| **Oracle Cloud Always Free** | **Chosen.** An ARM server with 2 CPUs and 12 GB RAM that stays on, with a disk that keeps your data. |

## Architecture

```
 laptop (training) ── git push ──► GitHub Actions ─────────────────────────────► Oracle VM (k3s Kubernetes)
   finetune_collected.py           1. lint + 27 tests (incl. model regression)        Traefik ── HTTPS (Let's Encrypt)
   registry.json (model version)   2. validate Kubernetes manifests                    │
   pull_collected.py ◄── confirmed 3. build image amd64 + arm64                        isolate pod ── models, /readyz, /metrics
                         plates     4. start the real container, analyse a plate       │     └ data volume (photos, confirmations)
                                    5. publish to ghcr.io                              redis pod (rate limits, network-isolated)
                                    6. SSH → redeploy.sh → auto-rollback on failure    nightly backup CronJob
                                    every 30 min: uptime check → GitHub issue if down
```

## One-time setup (about 30 minutes)

### 1. Push the code
On your laptop, in the project folder:
```
git add -A
git commit -m "Production: k8s, CI/CD, MLOps, monitoring"
git push
```
Open GitHub → **Actions** and wait for **ci-cd** to turn green (about 25 minutes the first time, faster afterwards thanks to caching).
The deploy step is skipped at this point. That's expected, because there's no server yet.

Then make the image public, so the server can download it: GitHub → your profile → **Packages** → **isolate** →
**Package settings** → **Change visibility** → **Public**.

### 2. Create the free server
1. Sign up at cloud.oracle.com. A card is required for identity checks; Always Free resources are not charged.
2. **Strongly recommended:** upgrade the account to **Pay As You Go**. Always Free resources stay free, but Oracle can
   reclaim idle free-tier servers (CPU below 20% for 7 days), and a lab app is idle most of the time.
   Add a **budget alert** of 1 USD under Billing so you would hear about any charge.
3. Go to **Compute → Instances → Create instance**:
   - Image: **Ubuntu 24.04**
   - Shape: **Ampere VM.Standard.A1.Flex**, 2 OCPU, 12 GB
   - Add your SSH public key (or let Oracle generate one and download it).
4. Open the web ports. Go to Instance → **Subnet** → **Security List** → **Add Ingress Rules** and add two rules:
   source `0.0.0.0/0`, TCP, destination port **80**; same again for port **443**.

If you see "Out of capacity", try another availability domain or retry later. It's common for the ARM shape.

### 3. Install everything on the server (one command)
```
ssh ubuntu@<server-ip>
curl -fsSL https://raw.githubusercontent.com/saipavaniv/isolate_deeplearning_project/main/deploy/oracle/setup-k3s.sh -o setup.sh
EMAIL=you@example.com bash setup.sh
```
This installs:
- Kubernetes (k3s)
- HTTPS certificates
- a generated admin key
- Isolate itself

At the end it prints your address, such as `https://129-146-1-2.sslip.io`, and the admin key. Keep the key.

### 4. Turn on automatic deployment
On your laptop (PowerShell):
```
ssh-keygen -t ed25519 -f isolate_deploy -N ""
type isolate_deploy.pub | ssh ubuntu@<server-ip> "cat >> ~/.ssh/authorized_keys"
```
In GitHub, go to repo → **Settings → Secrets and variables → Actions → New repository secret** and add:

| Name | Value |
|---|---|
| `DEPLOY_HOST` | server IP |
| `DEPLOY_USER` | `ubuntu` |
| `DEPLOY_SSH_KEY` | the whole content of the file `isolate_deploy` (the private key) |
| `PUBLIC_URL` | the `https://…sslip.io` address |

Delete the two `isolate_deploy` files from the laptop afterwards. From now on **every push to main is tested and deployed**.
If a new version fails to start, the previous version is restored automatically.

### 5. (Optional) Put the web page on GitHub Pages

GitHub Pages only serves files, so it hosts the **page**; the analysis still runs on your server from step 3.
The `pages` workflow publishes `app/static` on every change to it and points it at your server.

1. Repo → **Settings → Pages → Build and deployment → Source: GitHub Actions**.
2. The server address comes from the `PUBLIC_URL` secret you already added. To use a different one, add a repository **variable** `ISOLATE_API_URL` (it takes priority).
3. The server must allow the Pages origin: `ISOLATE_CORS_ORIGINS` in `k8s/config.yaml` (set to `https://saipavaniv.github.io`; change it if the repo moves).
4. Run **Actions → pages → Run workflow**. The site appears at `https://<owner>.github.io/<repo>/`.

## Day-to-day

| Task | How |
|---|---|
| Release a change | `git push`; watch it in **Actions** |
| Is it up? | `https://<host>/readyz`. The **uptime** workflow checks every 30 min and opens a GitHub issue (e-mailed to you) if it's down. |
| Logs | `sudo k3s kubectl -n isolate logs deploy/isolate --tail=100` |
| Restart | `sudo k3s kubectl -n isolate rollout restart deploy/isolate` |
| Roll back by hand | `sudo k3s kubectl -n isolate rollout undo deploy/isolate` |
| Metrics (Prometheus format) | `curl -H "X-Admin-Token: <key>" https://<host>/metrics` |
| Backups | nightly at 03:17 into the data volume `backups/` (7 kept); off-server copy: `pull_collected.py` |

## MLOps loop: improving the models from real use

1. **Collect.** Users analyse plates and confirm or correct the results. Confirmed plates are ground truth (data volume).
2. **Monitor.** `/metrics` exports model-quality signals from production:
   - `isolate_colony_verify_abs_error_pct`: how far the model's count was from the user-confirmed count
   - `isolate_zone_adjust_mm`: how far users dragged zone edges
   - `isolate_plate_type_corrections_total`: how often the plate type was wrong

   When these drift up, it's time to retrain.
3. **Pull the data to the laptop:** `python ml\pull_collected.py https://<host> <admin-key>`
4. **Fine-tune with a gate:** `python ml\finetune_collected.py colony` (or `zones`). The new model is installed only
   if it is at least as good on the original test plates *and* on held-out user plates. Every run is logged to
   `runs/experiments.jsonl`, and to MLflow if you `pip install mlflow` (then `mlflow ui`).
5. **Version.** A promotion bumps the model version in `runs/registry.json` (sha256 fingerprint, metrics, history, backup path).
6. **Ship.** `git add runs && git commit -m "colony model v2" && git push`. CI runs the model regression tests
   (known plates must still be counted correctly), then deploys. The running version is shown in Training data and in
   `/metrics` (`isolate_model_info`).

## Security in production
- HTTPS only (HTTP redirects to HTTPS), security headers, protection against cross-site requests, strict upload checks.
- Rate limits per real client IP, shared through Redis. Redis accepts connections only from the app (NetworkPolicy).
- Containers run as a non-root user with a read-only file system and no Linux capabilities, under the Kubernetes
  "restricted" Pod Security level.
- The admin key is stored as a Kubernetes Secret, never in git. `/metrics` and Training data require it from outside.
- Plate-type corrections only change the shared classifier memory after the user **confirms** the corrected
  result, so random clicks cannot poison it.

## Run the same container locally
`docker compose up -d --build`, then open http://localhost:8000. This needs Docker Desktop.
