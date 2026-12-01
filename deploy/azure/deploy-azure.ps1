<#
  Isolate: one-script deployment to Azure for Students (no credit card; cannot charge you - when the credit is used up the
  subscription is simply disabled).

  Run from the project folder in PowerShell:
      powershell -ExecutionPolicy Bypass -File deploy\azure\deploy-azure.ps1 -Email you@example.com

  What it does (safe to run again; it reuses what already exists):
    1. installs the Azure CLI if needed and signs you in (a browser window opens)
    2. creates a server: Ubuntu 24.04, 2 CPUs, 4-8 GB RAM, trying regions/sizes your student subscription allows
    3. opens ports 80 and 443
    4. installs Kubernetes (k3s), HTTPS and Isolate on it (deploy/oracle/setup-k3s.sh works on any Ubuntu server)
    5. prints your link and admin key, and (optionally) sets the GitHub secrets for automatic deployments
#>
param(
  [Parameter(Mandatory = $true)][string]$Email,
  [string]$ResourceGroup = 'isolate-rg',
  [string]$VmName = 'isolate',
  [string]$User = 'azureuser'
)
$ErrorActionPreference = 'Continue'   # PowerShell 5.1 would abort on harmless warnings from az/ssh; exit codes are checked instead
function Say($t) { Write-Host "`n== $t" -ForegroundColor Magenta }
function Fail($t) { Write-Host "`n!! $t" -ForegroundColor Red; exit 1 }

# ------------------------------------------------------------------ 1. Azure CLI + sign-in
Say '1/6  Azure CLI'
$az = (Get-Command az -ErrorAction SilentlyContinue).Source
if (-not $az) {
  $guess = 'C:\Program Files\Microsoft SDKs\Azure\CLI2\wbin\az.cmd'
  if (-not (Test-Path $guess)) {
    Write-Host 'Installing Azure CLI (one time, about 2 minutes)...'
    winget install -e --id Microsoft.AzureCLI --silent --accept-package-agreements --accept-source-agreements | Out-Host
  }
  if (Test-Path $guess) { $az = $guess } else { Fail 'Azure CLI did not install. Install it from https://aka.ms/installazurecliwindows and run this script again.' }
}
function Az { & $az @args; if ($LASTEXITCODE -ne 0) { Fail "az $($args -join ' ') failed" } }
function AzJson { $t = (& $az @args 2>$null | Out-String).Trim(); if ($t -and $t -ne 'null') { $t | ConvertFrom-Json } }   # PS 5.1-safe
& $az config set core.login_experience_v2=off --only-show-errors 2>$null | Out-Null   # no hidden 'pick a subscription' prompt

$acct = AzJson account show
if (-not $acct) {
  Write-Host 'A browser window will open: sign in with the account you used for Azure for Students.'
  & $az login --only-show-errors | Out-Null
}
$subs = @(AzJson account list --only-show-errors)
$sub = $subs | Where-Object { $_.name -like '*Student*' -and $_.state -eq 'Enabled' } | Select-Object -First 1
if (-not $sub) { $sub = $subs | Where-Object { $_.state -eq 'Enabled' } | Select-Object -First 1 }
if (-not $sub) { Fail 'No active Azure subscription found. Finish the Azure for Students sign-up first (azure.microsoft.com/free/students).' }
Az account set --subscription $sub.id
Write-Host "Using subscription: $($sub.name)"
if ($sub.name -notlike '*Student*') {
  Write-Host "This is not an 'Azure for Students' subscription. Other subscriptions CAN charge money." -ForegroundColor Yellow
  if ((Read-Host 'Continue anyway? (y/N)') -ne 'y') { exit 1 }
}
foreach ($ns in 'Microsoft.Compute', 'Microsoft.Network') { & $az provider register --namespace $ns --only-show-errors | Out-Null }

# ------------------------------------------------------------------ 2. SSH key
Say '2/6  SSH key'
$ssh = Join-Path $HOME '.ssh'; New-Item -ItemType Directory -Force -Path $ssh | Out-Null
$key = Join-Path $ssh 'oracle_isolate'          # re-uses the key you already made; created if missing
if (-not (Test-Path $key)) { ssh-keygen -q -t ed25519 -f $key -N '""' | Out-Null }
if (-not (Test-Path "$key.pub")) { Fail "Missing $key.pub" }

# ------------------------------------------------------------------ 3. server
Say '3/6  Server (tries the regions and sizes your student subscription allows)'
$found = @(AzJson vm list --query "[?name=='$VmName']" --only-show-errors) | Select-Object -First 1
if ($found) { $ResourceGroup = $found.resourceGroup; Write-Host "Re-using existing server in $($found.location)" }
else {
  $regions = 'centralindia', 'southindia', 'westindia', 'southeastasia', 'eastasia', 'uaenorth', 'northeurope', 'westeurope', 'eastus', 'eastus2', 'westus2', 'westus3', 'canadacentral', 'koreacentral', 'japaneast', 'australiaeast'
  # cheapest first: ARM 4 GB, AMD 4 GB, Intel 4 GB, ARM 8 GB
  $sizes = @(
    @{ size = 'Standard_B2pls_v2'; image = 'Canonical:ubuntu-24_04-lts:server-arm64:latest' },
    @{ size = 'Standard_B2als_v2'; image = 'Canonical:ubuntu-24_04-lts:server:latest' },
    @{ size = 'Standard_B2s';      image = 'Canonical:ubuntu-24_04-lts:server:latest' },
    @{ size = 'Standard_B2ps_v2';  image = 'Canonical:ubuntu-24_04-lts:server-arm64:latest' }
  )
  $made = $false; $out = ''
  foreach ($r in $regions) {
    $rg = "$ResourceGroup-$r"                     # one group per region: a failed region is removed as a whole
    & $az group create -n $rg -l $r --only-show-errors 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Host "  $r not allowed for this subscription"; continue }
    foreach ($s in $sizes) {
      Write-Host "  trying $($s.size) in $r ..." -NoNewline
      $out = & $az vm create -g $rg -n $VmName -l $r --size $s.size --image $s.image `
        --admin-username $User --ssh-key-values "$key.pub" --public-ip-sku Standard `
        --os-disk-size-gb 30 --storage-sku StandardSSD_LRS --only-show-errors 2>&1
      if ($LASTEXITCODE -eq 0) { Write-Host ' created' -ForegroundColor Green; $made = $true; $ResourceGroup = $rg; break }
      Write-Host ' not available'
    }
    if ($made) { break }
    & $az group delete -n $rg --yes --no-wait --only-show-errors 2>$null | Out-Null   # remove leftovers of this region
  }
  if (-not $made) { Fail "Could not create a server in any allowed region. Last error:`n$out" }
}
$ip = (& $az vm show -d -g $ResourceGroup -n $VmName --query publicIps -o tsv).Trim()
if (-not $ip) { Fail 'The server has no public IP address.' }
Write-Host "Server IP: $ip"

# ------------------------------------------------------------------ 4. ports
Say '4/6  Opening ports 80 and 443'
& $az vm open-port -g $ResourceGroup -n $VmName --port 80,443 --priority 900 --only-show-errors 2>$null | Out-Null
Write-Host 'done'

# ------------------------------------------------------------------ 5. install
Say '5/6  Installing Kubernetes, HTTPS and Isolate on the server (10-20 minutes; output below)'
$opts = @('-i', $key, '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30', '-o', 'ConnectTimeout=20')
for ($i = 0; $i -lt 30; $i++) { ssh @opts "$User@$ip" 'true' 2>$null; if ($LASTEXITCODE -eq 0) { break }; Start-Sleep 10 }
$remote = "curl -fsSL https://raw.githubusercontent.com/saipavaniv/isolate_deeplearning_project/main/deploy/oracle/setup-k3s.sh -o setup.sh && EMAIL='$Email' bash setup.sh"
ssh @opts "$User@$ip" $remote
if ($LASTEXITCODE -ne 0) { Fail 'Setup on the server stopped with an error (see the lines above). Run this script again; it continues where it stopped.' }
$admin = (ssh @opts "$User@$ip" 'cat ~/isolate-config/admin-key.txt').Trim()
$url = 'https://' + ($ip -replace '\.', '-') + '.sslip.io'

# ------------------------------------------------------------------ 6. GitHub automatic deployments (optional)
Say '6/6  Automatic deployments from GitHub (optional)'
if ((Read-Host 'Set the 4 GitHub secrets now so every git push deploys automatically? (y/N)') -eq 'y') {
  $gh = (Get-Command gh -ErrorAction SilentlyContinue).Source
  if (-not $gh) { winget install -e --id GitHub.cli --silent --accept-package-agreements --accept-source-agreements | Out-Host; $gh = 'C:\Program Files\GitHub CLI\gh.exe' }
  & $gh auth status 2>$null; if ($LASTEXITCODE -ne 0) { & $gh auth login --web --git-protocol https }
  $dk = Join-Path $ssh 'isolate_deploy'
  if (-not (Test-Path $dk)) { ssh-keygen -q -t ed25519 -f $dk -N '""' | Out-Null }
  $pub = (Get-Content "$dk.pub" -Raw).Trim()
  ssh @opts "$User@$ip" "grep -qxF '$pub' ~/.ssh/authorized_keys || echo '$pub' >> ~/.ssh/authorized_keys"
  $repo = 'saipavaniv/isolate_deeplearning_project'
  & $gh secret set DEPLOY_HOST -R $repo -b $ip
  & $gh secret set DEPLOY_USER -R $repo -b $User
  & $gh secret set PUBLIC_URL -R $repo -b $url
  # feed the key file byte-for-byte (a PowerShell pipe would add Windows line endings and corrupt it)
  Start-Process -FilePath $gh -ArgumentList @('secret', 'set', 'DEPLOY_SSH_KEY', '-R', $repo) -RedirectStandardInput $dk -NoNewWindow -Wait
  Write-Host 'GitHub secrets set. Every push to main is now tested and deployed.' -ForegroundColor Green
}

Write-Host "`n================================================================" -ForegroundColor Green
Write-Host "  Isolate is live:  $url" -ForegroundColor Green
Write-Host "  Admin key:        $admin"
Write-Host '  (first visit: the HTTPS certificate can take 1-2 minutes)'
Write-Host "  Server login:     ssh -i $key $User@$ip"
Write-Host '  Remaining credit: portal.azure.com -> Subscriptions -> Azure for Students'
Write-Host "================================================================`n" -ForegroundColor Green
