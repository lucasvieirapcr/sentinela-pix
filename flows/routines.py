"""Rotinas agendadas com Prefect 3.

- diária (03:00): detecção de anéis, fila do analista e exportação dos rótulos;
- semanal (segunda, 04:00): features com os rótulos novos, retreino do desafiante e
  comparação com o campeão. Nunca promove: a troca do campeão é `make promote`, com decisão
  de uma pessoa.

Cada passo roda o mesmo comando do Makefile num processo separado, então o que o agendador
executa é exatamente o que dá para rodar à mão.

Uso:
  python -m flows.routines diaria      roda a rotina diária uma vez
  python -m flows.routines semanal     roda a semanal uma vez
  python -m flows.routines agendar     deixa as duas agendadas (Ctrl+C para parar)
"""

from __future__ import annotations

import subprocess
import sys

from prefect import flow, get_run_logger, serve, task


@task(retries=1, retry_delay_seconds=30)
def step(module: str, *args: str) -> None:
    logger = get_run_logger()
    cmd = [sys.executable, "-m", module, *args]
    logger.info("Rodando: %s", " ".join(cmd[1:]))
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    for line in done.stdout.strip().splitlines()[-8:]:
        logger.info(line)
    if done.returncode != 0:
        logger.error(done.stderr[-2000:])
        raise RuntimeError(f"{module} terminou com código {done.returncode}")


@flow(name="sentinela-diaria")
def daily() -> None:
    step("graph.run")
    step("cases.run")
    step("cases.labels")


@flow(name="sentinela-semanal")
def weekly() -> None:
    step("cases.labels")
    step("features.historical")
    step("model.train", "--desafiante")
    step("evals.challenger")


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "diaria"
    if what == "diaria":
        daily()
    elif what == "semanal":
        weekly()
    elif what == "agendar":
        serve(
            daily.to_deployment(name="diaria", cron="0 3 * * *"),
            weekly.to_deployment(name="semanal", cron="0 4 * * 1"),
        )
    else:
        raise SystemExit(f"Opção desconhecida: {what} (use diaria, semanal ou agendar)")


if __name__ == "__main__":
    main()
