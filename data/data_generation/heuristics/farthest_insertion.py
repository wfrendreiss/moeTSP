import numpy as np
from .heuristic import HeuristicForTSP

class FarthestInsertion(HeuristicForTSP):
    def __init__(self, n):
        super().__init__(n)

    def name(self):
        return "Farthest Insertion"

    def build_tour(self):
        """
        Builds a TSP tour using the farthest-insertion (greedy on subtour) heuristic
        """
        tour = [0, 1] # start with a seed tour
        while len(tour) < self.n:
            remaining = []
            maxval = 0
            k_far = -1
            for k in range(self.n):
                if k in tour:
                    continue
                else:
                    c_max = max([self.norm(k, i) for i in tour])
                    if c_max > maxval:
                        k_far = k
                        maxval = c_max

            tour = self.insert(
                k=k_far,
                tour=tour
            )

        return tour
