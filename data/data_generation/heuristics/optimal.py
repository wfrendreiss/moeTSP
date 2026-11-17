"""Euclidean TSP solved with lazy subtour constraints and a certified gap."""
from itertools import combinations
import numpy as np
from .heuristic import HeuristicForTSP


class Optimal(HeuristicForTSP):
    def __init__(self, n, mip_gap=0.001, output_flag=False):
        super().__init__(n)
        if n < 1 or not 0 <= mip_gap <= 0.001:
            raise ValueError("Require n >= 1 and 0 <= mip_gap <= 0.001")
        self.mip_gap = mip_gap
        self.output_flag = output_flag
        self.objective = self.bound = self.gap = self.status = None

    def name(self):
        return "Optimal"

    @staticmethod
    def _cycles(n, selected):
        adjacency = [[] for _ in range(n)]
        for i, j in selected:
            adjacency[i].append(j)
            adjacency[j].append(i)
        if any(len(neighbors) != 2 for neighbors in adjacency):
            raise RuntimeError("Expected a degree-two integer solution")
        unseen = set(range(n))
        cycles = []
        while unseen:
            cycle = []
            current = min(unseen)
            while current in unseen:
                unseen.remove(current)
                cycle.append(current)
                current = next((j for j in adjacency[current] if j in unseen), cycle[0])
            cycles.append(cycle)
        return cycles

    def build_tour(self):
        """Return a zero-start tour, certified within 0.1% by default.

        Set mip_gap=0 for a proof of optimality to solver tolerances.
        No time limit is imposed; the configured Gurobi license is used.
        """
        import gurobipy as gp
        from gurobipy import GRB

        self.objective = self.bound = self.gap = self.status = None
        locs = np.asarray(self.locs, dtype=np.float64)
        if locs.shape != (self.n, 2) or not np.isfinite(locs).all():
            raise ValueError("Locations must be a finite (n, 2) coordinate array")
        if self.n <= 2:
            self.objective = 0.0 if self.n == 1 else float(2 * np.linalg.norm(locs[0] - locs[1]))
            self.bound, self.gap, self.status = self.objective, 0.0, GRB.OPTIMAL
            return list(range(self.n))

        pairs = list(combinations(range(self.n), 2))
        distances = {e: float(np.linalg.norm(locs[e[0]] - locs[e[1]])) for e in pairs}
        callback_errors = []
        with gp.Env(empty=True) as environment:
            environment.setParam("OutputFlag", int(self.output_flag))
            environment.start()
            with gp.Model("euclidean_tsp", env=environment) as model:
                edges = model.addVars(pairs, obj=distances, vtype=GRB.BINARY)
                model.addConstrs(
                    gp.quicksum(edges[min(i, j), max(i, j)]
                                for j in range(self.n) if j != i) == 2
                    for i in range(self.n)
                )
                model.Params.LazyConstraints = 1
                model.Params.MIPGap = self.mip_gap
                model.Params.MIPGapAbs = 0.0

                def eliminate_subtours(m, where):
                    if where != GRB.Callback.MIPSOL:
                        return
                    try:
                        values = m.cbGetSolution(edges)
                        cycles = self._cycles(self.n, [e for e in pairs if values[e] > 0.5])
                        for cycle in cycles:
                            if len(cycle) < self.n:
                                m.cbLazy(gp.quicksum(edges[min(i, j), max(i, j)]
                                                    for i, j in combinations(cycle, 2))
                                         <= len(cycle) - 1)
                    except Exception as error:
                        callback_errors.append(error)
                        m.terminate()

                model.optimize(eliminate_subtours)
                if callback_errors:
                    raise RuntimeError("Subtour elimination failed") from callback_errors[0]
                self.status = model.Status
                if model.SolCount == 0:
                    raise RuntimeError(f"Gurobi found no tour (status {self.status})")
                self.objective, self.bound, self.gap = model.ObjVal, model.ObjBound, model.MIPGap
                if self.status != GRB.OPTIMAL or self.gap > self.mip_gap + 1e-12:
                    raise RuntimeError(f"Requested gap not certified: status={self.status}, gap={self.gap}")
                cycles = self._cycles(self.n, [e for e in pairs if edges[e].X > 0.5])
                if len(cycles) != 1:
                    raise RuntimeError("Solver returned disconnected subtours")
                return cycles[0]
