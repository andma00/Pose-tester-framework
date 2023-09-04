import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


class DataVisualizer:
    def __init__(self, modelnames, subjects):
        self.modelresults = np.empty((0, 10))
        self.subjects = subjects
        self.models = modelnames
        #self.dataset = 'LSP'
        self.dataset = 'MotionCapture'
        self.suffix = ''
        if self.dataset == 'LSP':
            self.subjects = ['']


    def evaluateresultsformodelallsubjects(self):
        ious = np.empty((0, 10))
        maps = np.empty((0, 1))
        for modelname in self.models:
            for subject in self.subjects:
                df = pd.read_csv(f'/home/andreas/PycharmProjects/pythonProject2/Result/Accuracy/AP_{modelname}_{self.dataset}{subject}{self.suffix}.csv')
                # get last row as numpy array :
                lastrow = df.iloc[-1].to_numpy()
                # mean of lastrow :
                mean = np.mean(lastrow)
                ious = np.vstack((ious, lastrow))
                maps = np.vstack((maps, mean))
            print(f'average AP for {modelname} is {np.average(ious, axis=0)}')
            print(f'average AP.5 for {modelname} is {np.average(ious[:, 0])}')
            print(f'average AP.95 for {modelname} is {np.average(ious[:, -1])}')
            print(f'average map for {modelname} is {np.average(maps)}')
            #data = np.rot90(ious)
            if len(self.subjects) > 1:
                data = np.average(ious, axis=0)
            else:
                data = ious
            self.modelresults = np.vstack((self.modelresults, data))

    def plot_linechart(self):
        # iterate over every model and make one plot
        for i in range(len(self.models)):
            plt.plot(self.modelresults[i], label=self.models[i])

        plt.title(f'AP chart for {self.dataset} dataset')
        plt.xlabel('IoU (OKS) Threshold')
        plt.ylabel('AP')
        yax = plt.gca()
        yax.set_ylim([0, 1])
        # x axis are iou thresholds
        xax = plt.gca()
        xax.set_xlim([0, 9])
        xax.set_xticklabels(['0.5', '0.55', '0.6', '0.65', '0.7', '0.75', '0.8', '0.85', '0.9', '0.95'])
        plt.legend()
        plt.savefig(f"/home/andreas/PycharmProjects/pythonProject2/Result/OKS_{self.dataset}.png")
        plt.show()

if __name__ == '__main__':
    SUBJECTS = [
        '_AMa',
        '_AWalkaddour',
        '_CAkildyiz',
        '_CMetin',
        '_MZens'
    ]
    MODELNAMES = [
        'OpenPose',
        'MoveNet',
        'BlazePose',
        'MediaPipe',
        'YOLO v8',
        'Detectron',
        'Lightweight OpenPose',

    ]
    dv = DataVisualizer(MODELNAMES, SUBJECTS)
    dv.evaluateresultsformodelallsubjects()
    dv.plot_linechart()


