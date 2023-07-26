import cv2
import numpy as np
import Old.Frameworks.camera.Postprocessing as Postprocessing
from Old.Frameworks.camera import Constants, Preprocessing
from Old.Frameworks.camera.OtherBenchmark import OtherBenchmark
from Testing.Mediapipe.Mediapipe import Mediapipe
#from Testing.YOLO import YOLO
#from Testing.detectronPose import DetectronPose
from Testing.LightweightOpenpose.LWOpenpose import LWOpenpose
import Testing.fastposeTest as fastposeTest
import deeplake
import random
import tensorflow as tf

DATASET_POINTS = Constants.LSP
DATASET_EDGES = Constants.LSP_EDGES
DATASET_DEVIATION = Constants.LSP_DEVIATION

# posenet = OtherBenchmark('PoseNet','models/posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite',[257, 257],[1, 9, 17, 9],Constants.MOVENET_EDGES,DATASET_EDGES,Constants.POSENET,DATASET_POINTS,DATASET_DEVIATION)
openpose = OtherBenchmark(
    'OpenPose',
    '/home/andreas/PycharmProjects/pythonProject2/Testing/models/openpose_ildoonet.tflite',
    [368, 432],
    [1, 46, 54, 57],
    Constants.OPENPOSE_EDGES,
    DATASET_EDGES,
    Constants.OPENPOSE,
    DATASET_POINTS,
    DATASET_DEVIATION
)

movenet = OtherBenchmark(
    'MoveNet',
    '/home/andreas/PycharmProjects/pythonProject2/Testing/models/lite-model_movenet_singlepose_lightning_3.tflite',
    [192, 192],
    [1, 1, 17, 3],
    Constants.MOVENET_EDGES,
    DATASET_EDGES,
    Constants.MOVENET,
    DATASET_POINTS,
    DATASET_DEVIATION
)

mediapipe = OtherBenchmark(
    'MediaPipe (BlazePose)',
    '/home/andreas/PycharmProjects/pythonProject2/Testing/models/blazepose_model_lite_float32.tflite',
    [256, 256],
    [1, 195],
    Constants.BLAZEPOSE_EDGES,
    DATASET_EDGES,
    Constants.BLAZEPOSE,
    DATASET_POINTS,
    DATASET_DEVIATION
)

yolo = OtherBenchmark(
    'YOLO',
    '',
    [640, 320],
    [1, 17, 2],
    Constants.COCO_EDGES,
    DATASET_EDGES,
    Constants.COCO,
    DATASET_POINTS,
    DATASET_DEVIATION
)

detectron = OtherBenchmark(
    'Detectron',
    '',
    [640, 320],
    [1, 17, 2],
    Constants.COCO_EDGES,
    DATASET_EDGES,
    Constants.COCO,
    DATASET_POINTS,
    DATASET_DEVIATION
)

LWOpenPose = OtherBenchmark(
    'Lightweight OpenPose',
    '',
    [256, 256],
    [17, 2],
    Constants.OPENPOSE_EDGES,
    DATASET_EDGES,
    Constants.OPENPOSE,
    DATASET_POINTS,
    DATASET_DEVIATION
)

fastpose = OtherBenchmark(
    'FastPose',
    '',
    [256, 256],
    [17, 2],
    Constants.OPENPOSE_EDGES,
    DATASET_EDGES,
    Constants.OPENPOSE,
    DATASET_POINTS,
    DATASET_DEVIATION
)


sample_amount = 500
#random.seed(1337)
oks_threshold = 0.5
rando = random.randrange(0, 1000)
# rando = [400]
# rando = random.sample(range(0, 999), sample_amount)

ds = deeplake.load("hub://activeloop/lsp-test")
image = ds.images[rando].numpy()
groundtruth = ds.keypoints[rando].numpy()


# TODO this proves that the model output doesnt scale with width
#image = cv2.imread('/home/andreas/PycharmProjects/pythonProject2/Old/Frameworks/footage/test_image3.jpg')
#groundtruth = np.random.rand(14, 3) * np.array([image.shape[1], image.shape[0],1])

groundtruth = groundtruth.astype(np.float32)
groundtruth /= 1.75

# preds = posenet.get_preds_verbose(Preprocessing.posenet(image))
# keypoints, visibility = Postprocessing.posenet(preds[0],preds[1],image,8)
# posenet.infer_image(image, groundtruth, keypoints)

#padded_image = Preprocessing.openpose(image)
padded_image,groundtruth = Postprocessing.resize_image_and_keypoints(image,groundtruth,[368,432])

preds = openpose.get_preds(padded_image)
keypoints, visibility = Postprocessing.openpose(padded_image, preds, [368, 432])
openpose.infer_image(padded_image, groundtruth, keypoints, True, oks_threshold)

# preds = movenet.get_preds(Preprocessing.movenet(image))
# keypoints, visibility = Postprocessing.movenet(image,preds,[192,192])
# movenet.infer_image(image, groundtruth, keypoints,True,oks_threshold)

# lwopenpose = LWOpenpose()
# keypoints = lwopenpose.run_image(image)
# LWOpenPose.infer_image(image, groundtruth, keypoints, True, oks_threshold)

# mediapipeObject = Mediapipe()

# for i in rando:
#     print(f'Image {i}')
#     image = ds.images[i].numpy()
#     groundtruth = ds.keypoints[i].numpy()
#
#     keypoints = mediapipeObject.run(image)
#     mediapipe.infer_image(image, groundtruth, keypoints, False, oks_threshold)
#     print(f'average precision for mediapipe  :{mediapipe.getMeanAveragePrecision()}')

# keypoints = YOLO.run(image)
# yolo.infer_image(image, groundtruth, keypoints)
# print(f'average precision for yolo  :{yolo.getMeanAveragePrecision()}')

# keypoints = DetectronPose.run(image)
# detectron.infer_image(image, groundtruth, keypoints)


# keypoints = fastposeTest.run(image)
# print(keypoints)
