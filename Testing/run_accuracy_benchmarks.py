import cv2
import numpy as np
import Old.Frameworks.camera.Postprocessing as Postprocessing
from Old.Frameworks.camera import Constants, Preprocessing
from Old.Frameworks.camera.OtherBenchmark import OtherBenchmark
from Testing.Mediapipe.Mediapipe import Mediapipe
from Testing.YOLO.YOLO import YOLObench
from Testing.detectronPose import DetectronPose
from Testing.LightweightOpenpose.LWOpenpose import LWOpenpose
import Testing.fastposeTest as fastposeTest
import deeplake
import random
import tensorflow as tf

DATASET_POINTS = Constants.LSP
DATASET_EDGES = Constants.LSP_EDGES
DATASET_DEVIATION = Constants.LSP_DEVIATION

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
    'YOLO v8',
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
random.seed(0)
oks_threshold = 0.5
rando = random.randrange(0, 1000)
# rando = [400]
# rando = random.sample(range(0, 999), sample_amount)

#ds = deeplake.load("hub://activeloop/lsp-test")
#image = ds.images[rando].numpy()
#groundtruth = ds.keypoints[rando].numpy()


# TODO this proves that the model output doesnt scale with width
image = cv2.imread('/home/andreas/PycharmProjects/pythonProject2/Old/Frameworks/footage/test_image5.jpg')
groundtruth = np.random.rand(14, 3) * np.array([image.shape[1], image.shape[0],1])

groundtruth = groundtruth.astype(np.float32)
#groundtruth /= 1.75

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

#keypoints, visibility, padded_image,groundtruth = Postprocessing.openpose(openpose,image ,groundtruth, [368, 432])
#openpose.infer_image(padded_image, groundtruth, keypoints, True, oks_threshold)

#keypoints, visibility, padded_image,groundtruth = Postprocessing.movenet(movenet, image,groundtruth,[192,192])
#movenet.infer_image(padded_image, groundtruth, keypoints,True,oks_threshold)

#lwopenpose = LWOpenpose()
#keypoints = lwopenpose.run_image(image)
#LWOpenPose.infer_image(image, groundtruth, keypoints, True, oks_threshold)
#
#mediapipeObject = Mediapipe()
#keypoints = mediapipeObject.run(image)
#mediapipe.infer_image(image, groundtruth, keypoints, True, oks_threshold)
#
#yoloBench = YOLObench()
#keypoints = yoloBench.run(image)
#yolo.infer_image(image, groundtruth, keypoints, True, oks_threshold)

keypoints = DetectronPose.run(image)
detectron.infer_image(image, groundtruth, keypoints, True, oks_threshold)

keypoints = fastposeTest.run(image)
fastpose.infer_image(image, groundtruth, keypoints, True, oks_threshold)
#print(keypoints)

# for i in rando:
#     print(f'Image {i}')
#     image = ds.images[i].numpy()
#     groundtruth = ds.keypoints[i].numpy()
#
#     keypoints = mediapipeObject.run(image)
#     mediapipe.infer_image(image, groundtruth, keypoints, False, oks_threshold)
#     print(f'average precision for mediapipe  :{mediapipe.getMeanAveragePrecision()}')
#
# mediapipe.drawPrecisionGraph()
#print(f'average precision for yolo  :{yolo.getMeanAveragePrecision()}')


# preds = posenet.get_preds_verbose(Preprocessing.posenet(image))
# keypoints, visibility = Postprocessing.posenet(preds[0],preds[1],image,8)
# posenet.infer_image(image, groundtruth, keypoints)
