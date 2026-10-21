import numpy as np
from .heuristic import HeuristicForTSP

class Optimal(HeuristicForTSP):
    def __init__(self, n):
        super().__init__(n)

    def name(self):
        return "Optimal"

    def build_tour(self):
        """
        Builds the optimal TSP tour
        """
        pass