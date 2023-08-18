# benchmark on motion capture data
# offset frames parameter/variable for video and data
# ability to set frame step size (playback speed)
# ability to display video + data
import cv2
import numpy as np


class MotionCaptureTool:
    def __init__(self, subjects, offsetData, offsetVideo, frameStep):
        self.subjects = subjects
        self.offsetData = offsetData
        self.offsetVideo = offsetVideo
        self.frameStep = frameStep
        self.index = 0
        self.iterateSubjects()

    def iterateSubjects(self):
        print(f'Loading subject {self.subjects[self.index]}')
        self.VIDEO_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{self.subjects[self.index]}/video.mp4'
        self.DATA_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{self.subjects[self.index]}/keypoints.npy'
        self.video = cv2.VideoCapture(self.VIDEO_PATH)
        self.data = np.load(self.DATA_PATH)
        self.currentFrame = 0 + self.offsetVideo
        self.currentData = 0 + self.offsetData
        self.maxFrames = len(self.data)
        self.indices = range(0, self.maxFrames-self.frameStep ,self.frameStep)
        self.index += 1
        #yield subject



    def getFrame(self, i):
        self.currentFrame = i + self.offsetVideo
        self.video.set(cv2.CAP_PROP_POS_FRAMES, self.currentFrame)
        ret, frame = self.video.read()
        return frame

    def getKeypoints(self, i):
        self.currentData = i
        return self.data[self.currentData]
