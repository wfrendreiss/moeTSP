import numpy as np
from .heuristic import HeuristicForTSP

class NearestInsertion(HeuristicForTSP):
    def __init__(self, n):
        super().__init__(n)

    def name(self):
        return "Nearest Insertion"

    def build_tour(self):
        """
        Builds a TSP tour using the nearest-insertion (greedy on subtour) heuristic
        """
        tour = [0, 1] # start with a seed tour
        while len(tour) < self.n:
            remaining = []
            minval = 100
            k_near = -1
            for k in range(self.n):
                if k in tour:
                    continue
                else:
                    c_min = min([self.norm(k, i) for i in tour])
                    if c_min < minval:
                        k_near = k
                        minval = c_min

            tour = self.insert(
                k=k_near,
                tour=tour
            )

        return tour
