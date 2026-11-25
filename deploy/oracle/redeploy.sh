#!/usr/bin/env bash
# Deploy one image version to the k3s server; roll back automatically if it does not become ready.
# Called by GitHub Actions over SSH after CI has tested and published the image:  bash redeploy.sh <git-sha|latest>
set -euo pipefail
TAG=${1:-latest}
CFG=$HOME/isolate-config
K="sudo k3s kubectl"
[[ "$TAG" =~ ^[A-Za-z0-9._-]{1,72}$ ]] || { echo "bad tag"; exit 2; }

git -C "$HOME/isolate" fetch -q origin main && git -C "$HOME/isolate" reset -q --hard origin/main   # manifests follow git
sed -i "s/^\(    newTag:\).*/\1 $TAG/" "$CFG/kustomization.yaml"

echo "Deploying ghcr.io/saipavaniv/isolate:$TAG"
$K apply -k "$CFG"
if ! $K -n isolate rollout status deploy/isolate --timeout=15m; then
  echo "!! The new version did not become ready. Rolling back to the previous version."
  $K -n isolate logs deploy/isolate --tail=60 || true
  $K -n isolate rollout undo deploy/isolate
  $K -n isolate rollout status deploy/isolate --timeout=10m || true
  exit 1
fi
$K -n isolate get pods -o wide
echo "Deployed $TAG"
