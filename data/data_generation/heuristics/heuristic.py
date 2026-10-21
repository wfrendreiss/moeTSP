import numpy as np

class HeuristicForTSP:
    def __init__(self, n):
        self.n = n # number of nodes

    def write_output(self, tour):
        """
        Converts a tour into the format expected by the transformer
        """
        my_string = ""

        for i in range(self.n):
            my_string += f"{self.locs[i][0]} {self.locs[i][1]} "

        my_string += "output "

        for i in tour:
            my_string += f"{i + 1} "

        return my_string

    def set_locations(self, locs):
        self.locs = locs # location matrix

    def norm(self, i, j):
        return np.sqrt(
            (self.locs[i][0] - self.locs[j][0]) ** 2
            + (self.locs[i][1] - self.locs[j][1]) ** 2
            )
