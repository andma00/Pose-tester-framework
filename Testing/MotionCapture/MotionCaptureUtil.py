# benchmark on motion capture data
# offset frames parameter/variable for video and data
# ability to set frame step size (playback speed)
# ability to display video + data
import cv2
import numpy as np


class MotionCaptureTool:
    def __init__(self, videoPath, dataPath, offsetData=0, offsetVideo=0, frameStep=1):
        self.video = cv2.VideoCapture(videoPath)
        self.data = np.load(dataPath)
        self.offsetData = offsetData
        self.offsetVideo = offsetVideo
        self.frameStep = frameStep
        self.currentFrame = 0 + self.offsetVideo
        self.currentData = 0 + self.offsetData
        self.maxFrames = len(self.data)


    def getFrame(self, i):
        self.currentFrame = i + self.offsetVideo
        self.video.set(cv2.CAP_PROP_POS_FRAMES, self.currentFrame)
        ret, frame = self.video.read()
        return frame

    def getKeypoints(self, i):
        self.currentData = i
        return self.data[self.currentData]
