import numpy as np
import cv2
from ultralytics import YOLO
from Old.Frameworks.camera.Benchmark import HWMonitor
import time

from Testing.Stopwatch import Stopwatch


class YOLObench:
    def __init__(self):

        self.model = YOLO('yolov8n-pose.pt')  # load an official model
        self.hwmonitor = HWMonitor('YOLOv8')


    def run(self,image):
        results = self.model(image)  # predict on an image
        keypoints = results[0].keypoints
        if len(keypoints.xyn[0]) == 0:
            return np.zeros((17,2))

        return keypoints.xyn[0].numpy()

    def run_video(self,video):
        cap = cv2.VideoCapture(video)
        currentframe = 0
        while cap.isOpened():
            success, image = cap.read()
            startTime = time.time()

            if success:
                # Run YOLOv8 inference on the frame
                results = self.model(image)
                endTime = time.time()
                self.hwmonitor.frameTimes.append(endTime - startTime)
                if (self.hwmonitor.getAverageFrameTime() > self.hwmonitor.timeout) :
                     print("YOLOv8 : Frame time too high, exiting")
                     break
                # Visualize the results on the frame
                #annotated_frame = results[0].plot()
                #cv2.imshow("YOLOv8 Inference", annotated_frame)

                self.hwmonitor.run()
                #cv2.imshow('Frame', image)
                currentframe += 1
                print(f'Frame {currentframe} : {endTime - startTime}')
                # Break the loop if 'q' is pressed
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                # Break the loop if the end of the video is reached
                break

        # Release the video capture object and close the display window

        cap.release()
        cv2.destroyAllWindows()
