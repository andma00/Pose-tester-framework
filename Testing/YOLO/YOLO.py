import numpy as np
from ultralytics import YOLO
import cv2
from Old.Frameworks.camera.Benchmark import HWMonitor
import time

from Testing.Stopwatch import Stopwatch


class YOLObench:
    def __init__(self):
        self.model = YOLO('yolov8n-pose.pt')  # load an official model
        self.hwmon = HWMonitor('YOLOv8')
        self.stopwatch = Stopwatch('YOLOv8')


    def run(self,image):
        results = self.model(image)  # predict on an image
        keypoints = results[0].keypoints
        if len(keypoints.xyn[0]) == 0:
            return np.zeros((17,2))

        return keypoints.xyn[0].numpy()

    def run_video(self,video):
        cap = cv2.VideoCapture(video)
        while cap.isOpened():
            success, image = cap.read()
            self.stopwatch.start()
            self.hwmon.run()

            if success:
                # Run YOLOv8 inference on the frame
                results = self.model(image)
                self.stopwatch.stop()

                # Visualize the results on the frame
                #annotated_frame = results[0].plot()
                #cv2.imshow("YOLOv8 Inference", annotated_frame)

                cv2.putText(image, str(int(self.stopwatch.getcurrentLatency()*1000)), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow('Frame', image)

                # Break the loop if 'q' is pressed
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                # Break the loop if the end of the video is reached
                break

        # Release the video capture object and close the display window

        cap.release()
        cv2.destroyAllWindows()
        self.stopwatch.evaluate()
        self.hwmon.evaluate()
