$ErrorActionPreference = "Continue"
for ($i = 1; $i -le 20; $i++) {
    Start-Sleep -Seconds 240
    $out = (wsl -d Ubuntu -- bash -lc 'export PATH="$HOME/.local/bin:$PATH"; export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring; colab exec -s bench-a100 --timeout 120 -f /mnt/d/projects/bozkurt/scripts/colab_train_status.py') -join "`n"
    Write-Output "=== poll $i $(Get-Date -Format HH:mm:ss) ==="
    Write-Output $out
    if ($out -notmatch "alive=True") {
        Write-Output "TRAINING_DONE_OR_GONE"
        break
    }
}
Write-Output "POLLER_FINISHED"
