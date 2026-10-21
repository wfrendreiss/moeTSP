import numpy as np
from .heuristic import HeuristicForTSP

class NearestNeighbor(HeuristicForTSP):
    def __init__(self, n):
        super().__init__(n)

    def name(self):
        return "Nearest Neighbor"

    def build_tour(self):
        """
        Builds a TSP tour using the nearest-neighbor (greedy) heuristic
        """
        current = 0
        visited = [0]

        while len(visited) < self.n:
            lengths = [self.norm(current, j) for j in range(self.n)]
            mindex = self.n + 1
            minval = 100 # too big
            for j in range(self.n):
                if j in visited:
                    pass
                else:
                    if lengths[j] < minval:
                        mindex = j
                        minval = lengths[j]

            current = mindex
            visited.append(mindex)

        return visited # visited retains the order of addition, which is exactly the tour

