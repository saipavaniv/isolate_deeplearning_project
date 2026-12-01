#!/usr/bin/env bash
# One-time setup of a fresh Oracle Cloud "Always Free" Ubuntu VM (Ampere/ARM or AMD) as a single-node Kubernetes (k3s) server
# running Isolate with HTTPS.  Run on the VM:
#
#   curl -fsSL https://raw.githubusercontent.com/saipavaniv/isolate_deeplearning_project/main/deploy/oracle/setup-k3s.sh -o setup.sh
#   EMAIL=you@example.com bash setup.sh
#
# Optional: HOST=isolate.yourdomain.com (default: <public-ip-with-dashes>.sslip.io, a free wildcard DNS name).
# Safe to run again: every step checks what is already done.
set -euo pipefail
REPO=${REPO:-https://github.com/saipavaniv/isolate_deeplearning_project.git}
EMAIL=${EMAIL:?Set EMAIL=you@example.com (Let\'s Encrypt sends certificate notices there)}
CFG=$HOME/isolate-config
K="sudo k3s kubectl"
say() { printf '\n\033[1;35m== %s\033[0m\n' "$*"; }

say "1/7  Packages"
sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git curl openssl iptables-persistent >/dev/null

say "2/7  Firewall: allow web traffic (Oracle images ship REJECT rules that also break Kubernetes networking)"
sudo iptables -C INPUT -p tcp -m multiport --dports 80,443 -j ACCEPT 2>/dev/null || sudo iptables -I INPUT 1 -p tcp -m multiport --dports 80,443 -j ACCEPT
while sudo iptables -C INPUT -j REJECT --reject-with icmp-host-prohibited 2>/dev/null; do sudo iptables -D INPUT -j REJECT --reject-with icmp-host-prohibited; done
while sudo iptables -C FORWARD -j REJECT --reject-with icmp-host-prohibited 2>/dev/null; do sudo iptables -D FORWARD -j REJECT --reject-with icmp-host-prohibited; done
sudo netfilter-persistent save >/dev/null
echo "OS firewall open for 80/443 (the cloud provider firewall must allow them too; the Azure script does this for you)."

say "3/7  Kubernetes (k3s, includes the Traefik ingress controller)"
if ! command -v k3s >/dev/null; then curl -sfL https://get.k3s.io | sudo sh -s - --write-kubeconfig-mode 644; fi
for i in $(seq 1 60); do $K get nodes 2>/dev/null | grep -q ' Ready' && break; sleep 5; done
$K get nodes

say "4/7  cert-manager (free HTTPS certificates)"
if ! $K get ns cert-manager >/dev/null 2>&1; then
  CM=$(curl -fsSL https://api.github.com/repos/cert-manager/cert-manager/releases/latest | grep -m1 '"tag_name"' | cut -d'"' -f4)
  $K apply -f "https://github.com/cert-manager/cert-manager/releases/download/${CM}/cert-manager.yaml"
fi
$K -n cert-manager rollout status deploy/cert-manager-webhook --timeout=5m

say "5/7  Code and configuration"
[ -d "$HOME/isolate/.git" ] || git clone -q "$REPO" "$HOME/isolate"
git -C "$HOME/isolate" pull -q --ff-only || true
IP=$(curl -fsS https://api.ipify.org || curl -fsS ifconfig.me)
HOST=${HOST:-$(echo "$IP" | tr . -).sslip.io}
mkdir -p "$CFG" && chmod 700 "$CFG"
cat > "$CFG/kustomization.yaml" <<YAML
# Server-specific settings (not in git). Edited by redeploy.sh (image tag) and this script (host).
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources:
  - ../isolate/k8s
images:
  - name: ghcr.io/saipavaniv/isolate
    newTag: latest
patches:
  - target: {kind: Ingress, name: isolate}
    patch: |-
      - {op: replace, path: /spec/tls/0/hosts/0, value: $HOST}
      - {op: replace, path: /spec/rules/0/host, value: $HOST}
YAML
sed "s/EMAIL_PLACEHOLDER/$EMAIL/" "$HOME/isolate/k8s/cluster-issuer.yaml" | $K apply -f -

say "6/7  Admin key (protects Training data: view, export, delete)"
$K get ns isolate >/dev/null 2>&1 || $K create ns isolate
if ! $K -n isolate get secret isolate-secrets >/dev/null 2>&1; then
  KEY=$(openssl rand -hex 24); umask 077; echo "$KEY" > "$CFG/admin-key.txt"
  $K -n isolate create secret generic isolate-secrets --from-literal=ISOLATE_ADMIN_TOKEN="$KEY"
fi

say "7/7  Deploy"
bash "$HOME/isolate/deploy/oracle/redeploy.sh" latest

cat <<DONE

  Isolate is running:   https://$HOST
  (the HTTPS certificate can take 1-2 minutes on the very first start)
  Admin key:            $(cat "$CFG/admin-key.txt" 2>/dev/null || echo 'unchanged (see ~/isolate-config/admin-key.txt)')

  Add these GitHub repository secrets for automatic deployment (DEPLOY.md step 5):
    DEPLOY_HOST = $IP      DEPLOY_USER = $USER      PUBLIC_URL = https://$HOST
    DEPLOY_SSH_KEY = a private key whose public half is in ~/.ssh/authorized_keys on this VM
DONE
