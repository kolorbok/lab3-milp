"""Запуск сценариев, сравнений и измерений с сохранением лога HiGHS."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np

from generate_data import SEED, generate_data
from model import Instance, STATUS, greedy, solve, unpack, verify
from reporting import draw_plan, draw_scale, write_csv, write_json

ROOT = Path(__file__).resolve().parent
BENCHMARK_LIMIT = 5.0
REPETITIONS = 9


def timed(operation):
    start = perf_counter()
    result = operation()
    return result, perf_counter() - start


def median_time(operation):
    return median(timed(operation)[1] for _ in range(REPETITIONS))


def gap_percent(upper, lower):
    return 100 * (upper - lower) / upper


def verify_result(instance, result, formulation, integer):
    opening, flow = unpack(instance, result.x)
    check = verify(instance, opening, flow, float(result.fun), formulation, integer=integer)
    if not check["passed"]:
        raise RuntimeError(f"Решение не прошло независимую проверку: {formulation}")
    return opening, flow, check


def solve_logged(instance, name, formulation="compact", *, integer=True, time_limit=None):
    print(f"\n--- {name} ---", flush=True)
    result, elapsed = timed(lambda: solve(instance, formulation, integer=integer,
                                          log=True, time_limit=time_limit))
    print(f"{name} | {STATUS[result.status]} | {result.message}", flush=True)
    return result, elapsed


def benchmark(output):
    rows = []
    for site_count, client_count in ((6, 8), (10, 15), (20, 30), (40, 60)):
        instance = Instance.from_dict(generate_data(site_count, client_count, SEED))
        lp, lp_time = solve_logged(instance, f"Масштаб {site_count}×{client_count} LP", integer=False)
        result, elapsed = solve_logged(instance, f"Масштаб {site_count}×{client_count} MILP",
                                       time_limit=BENCHMARK_LIMIT)
        if lp.status != 0 or result.x is None or result.status not in (0, 1):
            raise RuntimeError("Для масштабирования нужны граница LP и допустимый MILP-план.")
        verify_result(instance, lp, "compact", False)
        verify_result(instance, result, "compact", True)
        rows.append({
            "sites": site_count, "clients": client_count, "seed": SEED, "time_limit_seconds": BENCHMARK_LIMIT,
            "lp_seconds": lp_time, "milp_seconds": elapsed, "status": STATUS[result.status],
            "lp_bound": lp.fun, "incumbent": result.fun, "branch_bound": result.mip_dual_bound,
            "branch_gap_percent": 100 * result.mip_gap, "branch_nodes": result.mip_node_count,
            "integrality_gap_upper_percent": gap_percent(result.fun, lp.fun),
        })
    write_csv(output / "scaling.csv", rows)
    draw_scale(rows, output / "scaling.png")


def run(data_path, output):
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    base = Instance.from_dict(raw)
    site = base.sites.index(raw["deficit_site"])
    deficit_capacity = base.capacity.copy()
    deficit_capacity[site] *= raw["deficit_factor"]
    stress_capacity = base.capacity.copy()
    stress_capacity[site] = 0
    scenarios = [
        ("Базовый", base),
        ("Дефицитный", replace(base, capacity=deficit_capacity)),
        ("Стрессовый", replace(base, capacity=stress_capacity,
                               demand=base.demand * raw["stress_demand_factor"])),
    ]
    checks, scenario_rows, flows, openings = {}, [], [], []

    def collect(name, instance, opening, flow, check):
        checks[name] = check
        openings.extend({"plan": name, **row} for row in check["sites"])
        flows.extend(
            {"plan": name, "site": site_id, "client": client_id, "flow": float(flow[i, j]),
             "unit_cost": float(instance.cost[i, j])}
            for i, site_id in enumerate(instance.sites)
            for j, client_id in enumerate(instance.clients)
        )

    base_result = None
    for name, instance in scenarios:
        result, elapsed = solve_logged(instance, name)
        row = {"scenario": name, "status": STATUS[result.status], "cost": None, "open_sites": "",
               "demand": float(instance.demand.sum()), "fixed": None, "freight": None,
               "branch_bound": None, "branch_gap_percent": None, "branch_nodes": None,
               "seconds": elapsed}
        if result.status == 0:
            y, x, check = verify_result(instance, result, "compact", True)
            collect(name, instance, y, x, check)
            row.update(cost=result.fun, open_sites=", ".join(s for s, value in zip(instance.sites, y)
                                                           if value > 0.5),
                       fixed=check["fixed"], freight=check["freight"],
                       branch_bound=result.mip_dual_bound, branch_gap_percent=100 * result.mip_gap,
                       branch_nodes=result.mip_node_count)
            if base_result is None and name == "Базовый":
                base_result = result
                draw_plan(raw, y, x, output / "base_plan.png")
        else:
            checks[name] = {"status": STATUS[result.status]}
        scenario_rows.append(row)

    if base_result is None:
        raise RuntimeError("Для сравнения необходим оптимум базового MILP.")
    forms = []
    for form in ("compact", "large-M", "strong"):
        lp, _ = solve_logged(base, f"{form} LP", form, integer=False)
        if lp.status != 0:
            raise RuntimeError(f"Нет оптимума релаксации: {form}")
        y, x, check = verify_result(base, lp, form, False)
        collect(f"LP {form}", base, y, x, check)
        mip = base_result if form == "compact" else solve_logged(base, f"{form} MILP", form)[0]
        if mip.status != 0 or abs(mip.fun - base_result.fun) > 1e-7:
            raise RuntimeError(f"Нет совпадения оптимумов MILP: {form}")
        if form != "compact":
            y, x, check = verify_result(base, mip, form, True)
            collect(f"MILP {form}", base, y, x, check)
        forms.append({
            "formulation": form, "lp_bound": lp.fun, "milp_optimum": mip.fun,
            "integrality_gap_percent": gap_percent(mip.fun, lp.fun),
            "branch_gap_percent": 100 * mip.mip_gap, "branch_nodes": mip.mip_node_count,
            "milp_median_ms": median_time(lambda: solve(base, form)) * 1000,
            "repetitions": REPETITIONS,
        })

    y, x = greedy(base)
    greedy_cost = float(base.fixed @ y + np.sum(base.cost * x))
    check = verify(base, y, x, greedy_cost, "compact", integer=True)
    if not check["passed"]:
        raise RuntimeError("Жадный план не прошёл независимую проверку.")
    collect("Жадный", base, y, x, check)
    write_csv(output / "heuristic.csv", [
        {"method": "MILP", "cost": base_result.fun, "gap_rub": 0, "gap_percent": 0,
         "median_ms": forms[0]["milp_median_ms"], "repetitions": REPETITIONS},
        {"method": "Жадный", "cost": greedy_cost, "gap_rub": greedy_cost - base_result.fun,
         "gap_percent": 100 * (greedy_cost - base_result.fun) / base_result.fun,
         "median_ms": median_time(lambda: greedy(base)) * 1000, "repetitions": REPETITIONS},
    ])
    write_csv(output / "scenarios.csv", scenario_rows)
    write_csv(output / "formulations.csv", forms)
    write_csv(output / "flows.csv", flows)
    write_csv(output / "openings.csv", openings)
    write_json(output / "verification.json", checks)
    benchmark(output)
    for row in scenario_rows:
        print(f"{row['scenario']}: {row['status']}, стоимость {row['cost']}, склады {row['open_sites']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/variant.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run(args.data, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "solver.log"
    with log_path.open("wb") as log:
        result = subprocess.run(
            [sys.executable, "-u", "-X", "utf8", str(Path(__file__).resolve()),
             "--worker", "--data", str(args.data), "--output", str(args.output)],
            stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise SystemExit(f"Расчёт завершился с ошибкой. Журнал: {log_path}")
    print("\n".join(log_path.read_text(encoding="utf-8").splitlines()[-3:]))
    print(f"Результаты: {args.output.resolve()}")


if __name__ == "__main__":
    main()
