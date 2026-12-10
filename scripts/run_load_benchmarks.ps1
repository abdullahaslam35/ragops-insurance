param(
    [string]$HostUrl = "http://localhost:8000",
    [string]$RunTime = "30s"
)

$usersList = @(1, 10, 25, 50, 100)
$replicasList = @(1, 2, 4)

New-Item -ItemType Directory -Force -Path "tests/load/results" | Out-Null

foreach ($r in $replicasList) {
    Write-Host "=== Scaling embedding & retrieval to $r replicas ==="
    docker compose up -d --scale embedding=$r --scale retrieval=$r --scale generation=$r
    Start-Sleep -Seconds 10

    foreach ($u in $usersList) {
        $spawnRate = [Math]::Min($u, 20)
        $prefix = "tests/load/results/r${r}_u${u}"
        Write-Host "Running Locust: replicas=$r, users=$u, spawn_rate=$spawnRate"
        locust -f tests/load/locustfile.py --headless -u $u -r $spawnRate -t $RunTime --host $HostUrl --csv $prefix
    }
}
