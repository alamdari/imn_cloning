import numpy as np
from scipy.stats import lognorm
from math import pow
from scipy import stats
from random import uniform, sample
from collections import defaultdict

class Urban_EPR:
    def __init__(self, s, loc, scale):
        self.rho = 0.6
        self.gamma = 0.21

        self.s = s
        self.loc = loc
        self.scale = scale

        # Minimum waiting time (in hours)
        self._min_wait_time = 20 / 60.0  # minimum waiting time

    def __weighted_random_selection(self, current_location):
        self.location2visits.values()
        locations = np.fromiter(self.location2visits.keys(), dtype=int)
        weights = np.fromiter(self.location2visits.values(), dtype=float)

        # remove the current location from locations
        currloc_idx = np.where(locations == current_location)[0][0]
        locations = np.delete(locations, currloc_idx)
        weights = np.delete(weights, currloc_idx)

        weights = weights / np.sum(weights)
        location = np.random.choice(locations, size=1, p=weights)
        return int(location[0])

    def __frequency_return(self, current_location):
        next_location = self.__weighted_random_selection(current_location)
        return next_location

    def __preferential_exploration(self, current_location):
        locations = np.arange(len(self.od_matrix[current_location]))
        weights = self.od_matrix[current_location]
        next_location = np.random.choice(locations, size=1, p=weights)[0]

        return next_location

    def __choose_location(self):
        S = len(self.location2visits)  # number of already visited locations

        if S == 0:  # home
            return self.__preferential_exploration(self.home)

        # Displacement: X = ∑ΔXi
        p_new = uniform(0, 1)
        if (p_new <= self.rho * pow(S, -self.gamma) and S != self.od_matrix.shape[
            0]) or S == 1:  # choose to return or explore
            current_location = self.trajectory[-1]
            return self.__preferential_exploration(current_location)
        else:
            return self.__frequency_return(self.trajectory[-1])

    def __choose_waiting_time(self):
        return int(round(lognorm.rvs(s=self.s, loc=self.loc, scale=self.scale, size=1000)[0]))

        # return  int(math.ceil(powerlaw.Lognormal(xmin=self._min_wait_time, parameters=[self.beta, self.tau]).generate_random()[0]))

    def move(self, spatial_tessellation=None, od_matrix=None, days=30):
        self.od_matrix = od_matrix
        self.spatial_tessellation = spatial_tessellation

        self.trajectory = []  # trajectory
        self.location2visits = defaultdict(int)
        # Python 3.9+ requires a sequence for random.sample, so wrap keys in list
        self.home = sample(list(self.spatial_tessellation.keys()), 1)[0]
        while self.spatial_tessellation[self.home] == 0:
            self.home = sample(list(self.spatial_tessellation.keys()), 1)[0]

        i = 0
        total_t_active = 0
        walk_nums = days*24

        # if self._type == 'Mobile':
        #     while i < walk_nums:
        #         waiting_time = self.__choose_waiting_time()
        #         total_t_active += waiting_time
        #
        #         if total_t_active <= self._t_active:
        #             # compare with tactive,if accumulative waiting time per day smaller:
        #             next_location = self.__choose_location()
        #             total_t_active += waiting_time
        #
        #             # Waiting
        #             for j in range(0, waiting_time):
        #                 self.trajectory.append(next_location)
        #                 self.location2visits[next_location] += 1
        #
        #             i += waiting_time
        #         else:
        #             # Active
        #             waiting_time = self._t_active - (total_t_active - waiting_time)
        #             next_location = self.__choose_location()
        #
        #             for j in range(0, waiting_time):
        #                 self.trajectory.append(next_location)
        #                 self.location2visits[next_location] += 1
        #             i += waiting_time
        #
        #             # Rest
        #             waiting_time = self.__choose_waiting_time()
        #             next_location = self.home
        #             for j in range(0, waiting_time):
        #                 self.trajectory.append(next_location)
        #                 self.location2visits[next_location] += 1
        #
        #             total_t_active = 0
        #
        #             i += waiting_time
        # else:
        while i < walk_nums:
            waiting_time = self.__choose_waiting_time()
            next_location = self.__choose_location()

            # Waiting
            for j in range(0, waiting_time):
                self.trajectory.append(next_location)
                self.location2visits[next_location] += 1

            i += waiting_time

        return self.trajectory[:days*24]