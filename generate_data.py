"""Воспроизводимая генерация площадок и клиентов."""

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
N, Q, Y = 2, 0, 26
SEED = 10_000 + 100 * Q + N


def generate_data(site_count=6, client_count=8, seed=SEED):
    rng = np.random.default_rng(seed)
    site_xy = rng.integers(0, 101, size=(site_count, 2))
    client_xy = rng.integers(0, 101, size=(client_count, 2))
    capacities = rng.integers(42, 66, size=site_count)
    demands = rng.integers(11, 20, size=client_count)
    fixed = rng.integers(320, 621, size=site_count)
    distances = np.linalg.norm(site_xy[:, None, :] - client_xy[None, :, :], axis=2)
    tariffs = 2 + np.rint(distances / 9).astype(int)
    return {
        "student": {"name": "Байбуров Альберт", "group": "Б24-507"},
        "assignment": {"N": N, "Q": Q, "Y": Y, "variant": 1 + (17 * N + 7 * Q + Y) % 20,
                       "seed": seed},
        "sites": [
            {"id": f"S{i}", "capacity": int(u), "fixed_cost": int(f), "xy": xy.tolist()}
            for i, (u, f, xy) in enumerate(zip(capacities, fixed, site_xy), 1)
        ],
        "clients": [
            {"id": f"C{j}", "demand": int(d), "xy": xy.tolist()}
            for j, (d, xy) in enumerate(zip(demands, client_xy), 1)
        ],
        "cost": tariffs.tolist(),
        "deficit_site": "S3",
        "deficit_factor": 0.5,
        "stress_demand_factor": 1.25,
    }


if __name__ == "__main__":
    path = ROOT / "data" / "variant.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(generate_data(), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    print(path)
