$ErrorActionPreference = "Continue"
$envPrefix = 'export PATH="$HOME/.local/bin:$PATH"; export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring; '

# Kod zip'i hazırla
wsl -d Ubuntu -- bash -lc 'cd /mnt/d/projects/bozkurt && /home/agnes/.local/bin/python3.12 -m zipfile -c /tmp/bozkurt_test.zip src tests scripts'
Write-Output "zip hazir"

$allocated = $false
for ($attempt = 1; $attempt -le 36; $attempt++) {
    $out = (wsl -d Ubuntu -- bash -lc "$envPrefix colab new -s train-v3 --gpu A100") -join "`n"
    Write-Output "deneme $attempt : $out"
    if ($out -match "Session READY") {
        $allocated = $true
        break
    }
    Start-Sleep -Seconds 600
}
if (-not $allocated) {
    Write-Output "A100 6 saat icinde acilmadi; pes edildi"
    exit 1
}

Write-Output "A100 acildi, veri ve kod yukleniyor..."
wsl -d Ubuntu -- bash -lc "$envPrefix colab upload -s train-v3 /tmp/bozkurt_test.zip /content/bozkurt_test.zip"
wsl -d Ubuntu -- bash -lc "$envPrefix colab upload -s train-v3 /mnt/c/Users/agnes/.cache/huggingface/token /content/hf_token"
wsl -d Ubuntu -- bash -lc "$envPrefix colab exec -s train-v3 --timeout 1800 -f /mnt/d/projects/bozkurt/scripts/colab_download_data.py"
wsl -d Ubuntu -- bash -lc "$envPrefix colab exec -s train-v3 --timeout 300 -f /mnt/d/projects/bozkurt/scripts/colab_run_v3.py"
Write-Output "V3 BASLATILDI (oturum: train-v3)"
