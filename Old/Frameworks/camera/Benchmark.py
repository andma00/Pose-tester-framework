import threading
import time

import pandas as pd
import psutil
import tensorflow as tf
import numpy as np
from matplotlib import pyplot as plt
import cv2


class Benchmark:
    def __init__(self, modelname='', modelpath='', inputdimensions=None, outputShape=None, edgeDict=None
                 , transpose_shape=(0, 1, 2, 3)):
        self.modelname = modelname
        self.inputdimensions = inputdimensions
        self.modelpath = modelpath
        self.interpreter = tf.lite.Interpreter(model_path=self.modelpath)
        self.interpreter.allocate_tensors()
        self.outputShape = outputShape
        self.transpose = transpose_shape

    def draw_keypoints(self, frame, keypoints, confidence_threshold):
        y, x, c = frame.shape
        shaped = np.squeeze(np.multiply(keypoints, [y, x, 1]))

        for kp in shaped:
            ky, kx, kp_conf = kp
            if kp_conf > confidence_threshold:
                cv2.circle(frame, (int(kx), int(ky)), 4, (0, 255, 0), -1)

    def draw_connections(self, frame, keypoints, edges, confidence_threshold):
        y, x, c = frame.shape
        shaped = np.squeeze(np.multiply(keypoints, [y, x, 1]))

        for edge, color in edges.items():
            p1, p2 = edge
            y1, x1, c1 = shaped[p1]
            y2, x2, c2 = shaped[p2]

            if (c1 > confidence_threshold) & (c2 > confidence_threshold):
                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)

    def run_performance_benchmark(self, footage_path=''):
        cap = cv2.VideoCapture(footage_path)
        hwmon = HWMonitor(self.modelname)
        while cap.isOpened():
            startTime = time.time()
            ret, frame = cap.read()
            if ret:
                # Reshape image
                img = frame.copy()
                img = tf.image.resize_with_pad(np.expand_dims(img, axis=0),
                                               self.inputdimensions[0],
                                               self.inputdimensions[1])
                input_image = tf.cast(img, dtype=tf.float32)
                input_image = np.transpose(input_image, self.transpose)
                # Setup input and output
                input_details = self.interpreter.get_input_details()
                output_details = self.interpreter.get_output_details()

                # Make predictions
                self.interpreter.set_tensor(input_details[0]['index'], np.array(input_image))
                self.interpreter.invoke()
                keypoints_with_scores = self.interpreter.get_tensor(output_details[0]['index'])
                keypoints_with_scores = tf.reshape(keypoints_with_scores, self.outputShape)

                # Rendering
                # draw_connections(frame, keypoints_with_scores, , 0.4)
                # draw_keypoints(frame, keypoints_with_scores, 0.4)

                cv2.imshow(f'Model:{self.modelname}', frame)

                # we are rendering as fast as possible
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                endTime = time.time()
                #self.frameTimes.append(endTime - startTime)
                hwmon.frameTimes.append(endTime - startTime)
                hwmon.run()

            else:
                break
        cap.release()
        cv2.destroyAllWindows()


class HWMonitor():
    def __init__(self, modelname,timeOut=1000,minFrames=100):
        self.cpuusage = []
        self.ramusage = []
        self.frameTimes = []
        self.modelname = modelname
        self.maxMemory = 16
        self.minFrames = minFrames
        self.timeout = timeOut

    def run(self):
        # Ram usage in GB
        self.ramusage.append(psutil.virtual_memory()[3] / 1000000000)
        # CPU Usage in percent over 1 second period
        self.cpuusage.append(psutil.cpu_percent(interval=None))

    def evaluate(self,subject):
        #print(f'the first 5 frames are truncated because there is a initialzition spike')
        npframetimes = np.array(self.frameTimes) * 1000
        #npframetimes = npframetimes[5:]

        plt.plot(np.trunc(npframetimes))
        plt.title(f'Frame time in ms for model: {self.modelname}')
        plt.xlabel('Frame')
        plt.ylabel('Value')
        yax = plt.gca()
        yax.set_ylim([0,self.timeout])
        self.savePlot(f"FrameTimes_{subject}")

        plt.plot(self.ramusage)
        plt.title(f'RAM usage in Gigabytes for model: {self.modelname}')
        plt.xlabel('Frame')
        plt.ylabel('GB')
        yax = plt.gca()
        yax.set_ylim([0, self.maxMemory])
        self.savePlot(f'RAM_{subject}')

        plt.plot(self.cpuusage)
        plt.title(f'CPU usage in percent for model: {self.modelname}')
        plt.xlabel('Frame')
        plt.ylabel('%')
        yax = plt.gca()
        yax.set_ylim([0, 100])
        self.savePlot(f'CPU_{subject}')
        self.saveResultsCSV(f'{subject}')

        print(f'Average frame time for {self.modelname}: {np.mean(npframetimes)} ms')
        print(f'Average RAM usage for {self.modelname}: {np.mean(self.ramusage)} GB')
        print(f'Average CPU usage for {self.modelname}: {np.mean(self.cpuusage)} %')

    def savePlot(self,filename):
        plt.savefig(f"/home/andreas/PycharmProjects/pythonProject2/Result/Performance/Performance_{self.modelname}_{filename}.png")
        plt.show()

    def saveResultsCSV(self,filename):
        # first column frame time, second column ram usage, third column cpu usage

        # if not same size then truncate
        if not len(self.frameTimes) == len(self.cpuusage) == len(self.ramusage):
            minsize = min(len(self.frameTimes), len(self.cpuusage), len(self.ramusage))
            self.frameTimes = self.frameTimes[:minsize]
            self.cpuusage = self.cpuusage[:minsize]
            self.ramusage = self.ramusage[:minsize]


        # Create a DataFrame
        df = pd.DataFrame({
            'Frametimes': self.frameTimes,
            'CPU Usage': self.cpuusage,
            'RAM Usage': self.ramusage
        })

        stats_df = pd.DataFrame({
            'Frametimes': [np.mean(self.frameTimes), np.min(self.frameTimes), np.max(self.frameTimes)],
            'CPU Usage': [np.mean(self.cpuusage), np.min(self.cpuusage), np.max(self.cpuusage)],
            'RAM Usage': [np.mean(self.ramusage), np.min(self.ramusage), np.max(self.ramusage)]
        }, index=['Average', 'Min', 'Max'])


        df.to_csv(f"/home/andreas/PycharmProjects/pythonProject2/Result/Performance_full_{self.modelname}_{filename}.csv", index=False)
        stats_df.to_csv(f"/home/andreas/PycharmProjects/pythonProject2/Result/Performance/Performance_stats_{self.modelname}_{filename}.csv", index=True)

    def getAverageFrameTime(self):
        if (len(self.frameTimes) > self.minFrames):
            print(f'Average frame time for {self.modelname}: {np.average(self.frameTimes[:self.minFrames])*1000} ms')
            return np.average(self.frameTimes[:self.minFrames])*1000
        else:
            return 0
