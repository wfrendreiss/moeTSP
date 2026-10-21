import numpy as np
from .heuristic import HeuristicForTSP

class FarthestInsertion(HeuristicForTSP):
    def __init__(self, n):
        super().__init__(n)

    def build_tour(self):
        """
        Builds a TSP tour using the farthest-insertion (anti-greedy on subtour) heuristic
        """
        pass
