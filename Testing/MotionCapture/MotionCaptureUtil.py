# benchmark on motion capture data
# offset frames parameter/variable for video and data
# ability to set frame step size (playback speed)
# ability to display video + data
import cv2
import numpy as np


class MotionCaptureTool:
    def __init__(self, offsetData, offsetVideo, frameStep,dataset):
        self.offsetData = offsetData
        self.offsetVideo = offsetVideo
        self.frameStep = frameStep
        self.dataset = dataset

    def load_video(self, subject):
        print(f'Loading subject {subject}')
        if self.dataset == 'MOCAP':
            self.VIDEO_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/{subject}/video.mp4'
            self.DATA_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/{subject}/keypoints.npy'
        elif self.dataset == 'INTENSE':
            self.VIDEO_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{subject}/video.mp4'
            self.DATA_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{subject}/keypoints.npy'
        self.video = cv2.VideoCapture(self.VIDEO_PATH)
        self.data = np.load(self.DATA_PATH)
        self.currentFrame = 0 + self.offsetVideo
        self.currentData = 0 + self.offsetData
        self.maxFrames = len(self.data)
        self.indices = range(0, self.maxFrames - self.frameStep, self.frameStep)

    def getFrame(self, i):
        self.currentFrame = i + self.offsetVideo
        self.video.set(cv2.CAP_PROP_POS_FRAMES, self.currentFrame)
        ret, frame = self.video.read()
        return frame

    def getKeypoints(self, i):
        self.currentData = i
        return self.data[self.currentData]

    def stop(self):
        self.video.release()
        cv2.destroyAllWindows()

    def displayImage(self, image):
        cv2.imshow(f"frame {self.currentFrame}", image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return False
