"""Модель размещения, HiGHS, независимая проверка и эвристика."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix, diags, eye, hstack, vstack

TOL = 1e-7
STATUS = {0: "optimal", 1: "limit_reached", 2: "infeasible", 3: "unbounded", 4: "solver_error"}


@dataclass(frozen=True)
class Instance:
    sites: tuple
    clients: tuple
    capacity: np.ndarray
    demand: np.ndarray
    fixed: np.ndarray
    cost: np.ndarray

    @classmethod
    def from_dict(cls, raw):
        return cls(
            tuple(site["id"] for site in raw["sites"]),
            tuple(client["id"] for client in raw["clients"]),
            np.array([site["capacity"] for site in raw["sites"]], dtype=float),
            np.array([client["demand"] for client in raw["clients"]], dtype=float),
            np.array([site["fixed_cost"] for site in raw["sites"]], dtype=float),
            np.array(raw["cost"], dtype=float),
        )


def linking_limits(instance, formulation):
    return instance.capacity * (1000 if formulation == "large-M" else 1)


def build(instance, formulation):
    site_count, client_count = instance.cost.shape
    arcs = np.arange(site_count * client_count)
    flow_to_site = csc_matrix((np.ones(arcs.size), (arcs // client_count, arcs)),
                             shape=(site_count, arcs.size))
    flow_to_client = csc_matrix((np.ones(arcs.size), (arcs % client_count, arcs)),
                               shape=(client_count, arcs.size))
    zeros_sites = csc_matrix((site_count, site_count))
    limits = linking_limits(instance, formulation)
    inequalities = [hstack((-diags(limits), flow_to_site), format="csc")]
    rhs = [np.zeros(site_count)]
    if formulation == "large-M":
        inequalities.append(hstack((zeros_sites, flow_to_site), format="csc"))
        rhs.append(instance.capacity)
    if formulation == "strong":
        arc_limits = np.minimum(instance.capacity[:, None], instance.demand).ravel()
        open_coefficients = csc_matrix((-arc_limits, (arcs, arcs // client_count)),
                                       shape=(arcs.size, site_count))
        inequalities.append(hstack((open_coefficients, eye(arcs.size)), format="csc"))
        rhs.append(np.zeros(arcs.size))
    return (
        np.r_[instance.fixed, instance.cost.ravel()],
        hstack((csc_matrix((client_count, site_count)), flow_to_client), format="csc"),
        inequalities, np.concatenate(rhs),
        np.r_[(instance.capacity > 0).astype(float), np.full(arcs.size, np.inf)],
    )


def solve(instance, formulation="compact", *, integer=True, log=False, time_limit=None):
    objective, demands, constraints, rhs, upper = build(instance, formulation)
    inequalities = vstack(constraints, format="csc")
    options = {"presolve": True, "disp": log}
    if time_limit is not None:
        options["time_limit"] = time_limit
    if integer:
        integrality = np.r_[np.ones(len(instance.sites), dtype=int),
                            np.zeros(instance.cost.size, dtype=int)]
        return milp(
            objective, integrality=integrality, bounds=Bounds(0, upper),
            constraints=[LinearConstraint(demands, instance.demand, instance.demand),
                         LinearConstraint(inequalities, -np.inf, rhs)],
            options={**options, "mip_rel_gap": 0.0},
        )
    return linprog(
        objective, A_ub=inequalities, b_ub=rhs, A_eq=demands, b_eq=instance.demand,
        bounds=np.column_stack((np.zeros(upper.size), upper)), method="highs-ds",
        options={**options, "primal_feasibility_tolerance": TOL,
                 "dual_feasibility_tolerance": TOL},
    )


def unpack(instance, vector):
    count = len(instance.sites)
    return vector[:count], vector[count:].reshape(instance.cost.shape)


def verify(instance, open_values, flow, reported_cost, formulation, *, integer):
    """Проверка массивов решения без обращения к солверу или его матрицам."""
    loads = flow.sum(axis=1)
    receipts = flow.sum(axis=0)
    big_m_reserve = linking_limits(instance, formulation) * open_values - loads
    arc_reserve = np.minimum(instance.capacity[:, None], instance.demand) * open_values[:, None] - flow
    fixed = float(instance.fixed @ open_values)
    freight = float(np.sum(instance.cost * flow))
    errors = {
        "demand_error": float(np.abs(receipts - instance.demand).max()),
        "stock_violation": float(np.maximum(loads - instance.capacity, 0).max()),
        "flow_nonnegative_violation": float(np.maximum(-flow, 0).max()),
        "opening_bounds_violation": float(np.maximum(
            np.maximum(-open_values, open_values - (instance.capacity > 0)), 0).max()),
        "big_m_violation": float(np.maximum(-big_m_reserve, 0).max()),
        "arc_link_violation": float(np.maximum(-arc_reserve, 0).max()) if formulation == "strong" else 0.0,
        "integrality_error": float(np.abs(open_values - np.rint(open_values)).max()) if integer else 0.0,
        "objective_error": abs(fixed + freight - reported_cost),
    }
    return {
        "passed": bool(np.isfinite(flow).all() and np.isfinite(open_values).all()
                       and np.isfinite(reported_cost) and max(errors.values()) <= TOL),
        "tolerance": TOL, "cost": fixed + freight, "fixed": fixed, "freight": freight,
        **errors,
        "sites": [
            {"site": site, "open": float(y), "load": float(load), "capacity": float(cap),
             "big_m_reserve": float(reserve)}
            for site, y, load, cap, reserve in zip(
                instance.sites, open_values, loads, instance.capacity, big_m_reserve)
        ],
        "clients": [
            {"client": client, "received": float(amount), "demand": float(demand)}
            for client, amount, demand in zip(instance.clients, receipts, instance.demand)
        ],
    }


def greedy(instance):
    """Выбирает склад с минимальными затратами на единицу новой поставки."""
    open_values = np.zeros(len(instance.sites))
    flow = np.zeros_like(instance.cost)
    remaining = instance.demand.copy()
    order_by_site = np.argsort(instance.cost, axis=1, kind="stable")
    while remaining.sum() > TOL:
        candidates = []
        for i in np.flatnonzero((open_values == 0) & (instance.capacity > 0)):
            available = instance.capacity[i]
            shipment = np.zeros_like(remaining)
            for j in order_by_site[i]:
                delivered = min(remaining[j], available)
                shipment[j] = delivered
                available -= delivered
                if available <= TOL:
                    break
            volume = shipment.sum()
            if volume > TOL:
                unit_cost = (instance.fixed[i] + instance.cost[i] @ shipment) / volume
                candidates.append((unit_cost, i, shipment))
        if not candidates:
            break
        _, i, shipment = min(candidates, key=lambda entry: entry[:2])
        open_values[i] = 1
        flow[i] = shipment
        remaining -= shipment
    return open_values, flow
