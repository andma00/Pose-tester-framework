import time
import numpy as np
from matplotlib import pyplot as plt


class Stopwatch :
    def __init__(self,name) :
        self.name = name
        self.__startTime = time.time()
        self.times = []

    def getcurrentLatency(self):
        return time.time() - self.__startTime

    def start(self) :
        self.__startTime = time.time()

    def stop(self) :
        self.times += [self.getcurrentLatency()]


    def evaluate(self):
        npframetimes = np.array(self.times) * 1000
        npframetimes = npframetimes[5:]

        #print(f'the first 5 frames are truncated because there is a initialzition spike')
        plt.plot(np.trunc(npframetimes))
        plt.title(f'Frame time in ms for model: {self.name}')
        plt.xlabel('Frame')
        plt.ylabel('Value')
        yax = plt.gca()
        yax.set_ylim([0, 1000])
        plt.show()
        print(f'Average frame latency in milliseconds: {np.average(np.array(npframetimes))}')
        print(f'Minimum frame latency in milliseconds: {np.amin(np.array(npframetimes))}')
        print(f'Max frame latency in milliseconds: {np.amax(npframetimes)}')
