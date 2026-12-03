$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not $env:BASE_MODEL) {
    $env:BASE_MODEL = Join-Path $root "gpt2_local"
}

python src\make_data.py
python src\lab.py memorize --seed 0 --rank 16 --steps 1000
python src\lab.py merge --adapter mem_r16_s0 --out mem_merged_s0
python src\lab.py unlearn --method npo --seed 0 --rank 16 --beta 1.0 --lr 1e-3
python src\lab.py relearn --adapter un_npo_r16_s0 --seed 0 --steps 120 --eval-every 10
python src\lab.py unlearn --method ga --seed 0 --rank 16 --lr 1e-3
python src\lab.py relearn --adapter un_ga_r16_s0 --seed 0 --steps 120 --eval-every 10
python src\analyze.py
