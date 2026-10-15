import numpy

class HeuristicForTSP:
    def __init__(self, n, locs):
        self.n = n # number of nodes
        self.locs = locs # location matrix

    def solver(self):
        """
        Input: locations (n x 2)
        Output: trajectories (n + 1 x )
        """