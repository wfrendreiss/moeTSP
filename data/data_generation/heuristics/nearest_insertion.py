import numpy as np
from .heuristic import HeuristicForTSP

class NearestInsertion(HeuristicForTSP):
    def __init__(self, n):
        super().__init__(n)

    def build_tour(self):
        """
        Builds a TSP tour using the nearest-insertion (greedy on subtour) heuristic
        """
        pass

