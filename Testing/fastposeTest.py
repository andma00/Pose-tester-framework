from Testing.fastpose.src.system.interface import AnnotatorInterface
import cv2

from Testing.fastpose.src.system.model_factory import ModelFactory


def run(image):
    #cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    pose_2d_model = ModelFactory.build_pose_2d_interface()
    pids, bboxes, poses_2d = [], [], []
    new_poses_2d, confidences = pose_2d_model.predict(image, bboxes, poses_2d)

    return new_poses_2d
