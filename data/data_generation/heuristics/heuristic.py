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

    def insert(self, k, tour):
        """
        Finds the cheapest place to insert k
        """
        minval = 100
        k_spot = -1
        for a in range(len(tour) - 1):
            b = a + 1
            """
            a & b are adjacent in the tour.

            Note: have to treat the end of the tour separately
            """
            i = tour[a]
            j = tour[b]
            c_i_k_j = self.norm(i, k) + self.norm(k, j) - self.norm(i, j)
            if c_i_k_j < minval:
                minval = c_i_k_j
                k_spot = b

        i = tour[-1]
        j = tour[0]
        c_i_k_j = self.norm(i, k) + self.norm(k, j) - self.norm(i, j)
        if c_i_k_j < minval:
            minval = c_i_k_j
            k_spot = len(tour)

        tour.insert(k_spot, k)
        return tour