"""Таблицы и графики расчёта."""

import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def draw_scale(rows, path):
    sizes = [row["sites"] for row in rows]
    fig, (time_ax, gap_ax) = plt.subplots(1, 2, figsize=(9.8, 3.8), layout="constrained")
    time_ax.plot(sizes, [row["milp_seconds"] for row in rows], "o-", label="MILP", color="#2563a1")
    time_ax.plot(sizes, [row["lp_seconds"] for row in rows], "s--", label="LP", color="#a75a23")
    time_ax.set(yscale="log", ylabel="Время, с", title="Время решения")
    gap_ax.plot(sizes, [row["integrality_gap_upper_percent"] for row in rows], "o-",
                color="#2563a1", label="Интегральный зазор (верхняя оценка)")
    gap_ax.plot(sizes, [row["branch_gap_percent"] for row in rows], "s--", color="#a75a23",
                label="Зазор ветвления")
    gap_ax.set(ylabel="Зазор, %", title="Зазоры на момент остановки")
    for ax in (time_ax, gap_ax):
        ax.set(xlabel="Кандидаты на открытие склада", xticks=sizes)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    fig.savefig(path, dpi=185)
    plt.close(fig)


def draw_plan(raw, open_values, flow, path):
    locations = np.array([site["xy"] for site in raw["sites"]])
    clients = np.array([client["xy"] for client in raw["clients"]])
    opened = open_values > 0.5
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    colors = ("#2c6597", "#a85c29", "#67894a")
    for color, i in zip(colors, np.flatnonzero(opened)):
        for j in np.flatnonzero(flow[i] > 1e-7):
            ax.plot([locations[i, 0], clients[j, 0]], [locations[i, 1], clients[j, 1]],
                    color=color, lw=0.7 + flow[i, j] / 8, alpha=0.72, zorder=1)
    ax.scatter(*locations[~opened].T, marker="s", s=50, facecolors="white",
               edgecolors="#7a8795", label="Закрытые площадки", zorder=3)
    ax.scatter(*locations[opened].T, marker="s", s=70, color="#17476f", label="Открытые склады", zorder=3)
    ax.scatter(*clients.T, s=42, color="#eee1b9", edgecolors="#403822", label="Клиенты", zorder=3)
    for i, item in enumerate(raw["sites"]):
        ax.annotate(item["id"], locations[i], xytext=(-6, 4), textcoords="offset points",
                    ha="right", fontsize=9, color="#173459")
    for j, item in enumerate(raw["clients"]):
        ax.annotate(item["id"], clients[j], xytext=(5, -7), textcoords="offset points",
                    fontsize=9, color="#342b1b")
    ax.set(xlim=(-5, 108), ylim=(-7, 107), xlabel="Координата X, км", ylabel="Координата Y, км",
           title="Базовый MILP-план. Ширина линии пропорциональна потоку")
    ax.grid(alpha=0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, fontsize=8)
    fig.savefig(path, dpi=185)
    plt.close(fig)
