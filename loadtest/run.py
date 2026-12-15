"""Roda o Locust em vários níveis de usuários simultâneos e guarda o resumo.

Uso (com a API no ar): python -m loadtest.run [--usuarios 1 8 16 32] [--duracao 40]
Saída: data/loadtest/resumo.json (lido por evals/latency_report.py)
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

OUT = Path("data/loadtest")


def run_level(users: int, seconds: int, host: str) -> dict:
    prefix = OUT / f"u{users}"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "locust",
            "-f",
            "loadtest/locustfile.py",
            "--host",
            host,
            "--headless",
            "-u",
            str(users),
            "-r",
            str(users),
            "-t",
            f"{seconds}s",
            "--csv",
            str(prefix),
            "--only-summary",
        ],
        check=True,
        capture_output=True,
    )
    with open(f"{prefix}_stats.csv", encoding="utf-8") as file:
        row = next(r for r in csv.DictReader(file) if r["Name"] == "/score")
    return {
        "usuarios": users,
        "requisicoes": int(row["Request Count"]),
        "falhas": int(row["Failure Count"]),
        "por_segundo": round(float(row["Requests/s"]), 1),
        "p50_ms": float(row["50%"]),
        "p95_ms": float(row["95%"]),
        "p99_ms": float(row["99%"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Teste de carga em níveis.")
    parser.add_argument("--usuarios", type=int, nargs="+", default=[1, 8, 16, 32])
    parser.add_argument("--duracao", type=int, default=40)
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--rotulo", default="1 processo")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "resumo.json"
    summary = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    levels = []
    for users in args.usuarios:
        result = run_level(users, args.duracao, args.host)
        levels.append(result)
        print(result)
    summary[args.rotulo] = levels
    target.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
