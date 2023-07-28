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
    [368, 432],[1, 46, 54, 57],
    Constants.OPENPOSE_EDGES,Constants.OPENPOSE,
    DATASET_EDGES,DATASET_POINTS,DATASET_DEVIATION
)

movenet = OtherBenchmark(
    'MoveNet',
    '/home/andreas/PycharmProjects/pythonProject2/Testing/models/lite-model_movenet_singlepose_lightning_3.tflite',
    [192, 192],[1, 1, 17, 3],
    Constants.MOVENET_EDGES,Constants.MOVENET,
    DATASET_EDGES,DATASET_POINTS,DATASET_DEVIATION
)
blazepose = OtherBenchmark(
    'MediaPipe (BlazePose)',
    '/home/andreas/PycharmProjects/pythonProject2/Testing/models/blazepose_model_lite_float32.tflite',
    [256, 256],[1, 195],
    Constants.BLAZEPOSE_EDGES,Constants.BLAZEPOSE,
    DATASET_EDGES,DATASET_POINTS,DATASET_DEVIATION
)

mediapipe = OtherBenchmark(
    'MediaPipe (BlazePose)',
    '',
    [256, 256],[1, 195],
    Constants.BLAZEPOSE_EDGES,Constants.BLAZEPOSE,
    DATASET_EDGES,DATASET_POINTS,DATASET_DEVIATION
)

yolo = OtherBenchmark(
    'YOLO v8',
    '',
    [640, 320],[1, 17, 2],
    Constants.COCO_EDGES,Constants.COCO,
    DATASET_EDGES,DATASET_POINTS,DATASET_DEVIATION
)

detectron = OtherBenchmark(
    'Detectron',
    '',
    [640, 320],[1, 17, 2],
    Constants.COCO_EDGES, Constants.COCO,
    DATASET_EDGES, DATASET_POINTS, DATASET_DEVIATION
)

LWOpenPose = OtherBenchmark('Lightweight OpenPose', '',
                            [256, 256], [17, 2],
                            Constants.OPENPOSE_EDGES, Constants.OPENPOSE,
                            DATASET_EDGES, DATASET_POINTS, DATASET_DEVIATION
                            )

sample_amount = 100
random.seed(1)
# rando = random.randrange(0, 1000)
# rando = [400]
rando = random.sample(range(0, 999), sample_amount)

ds = deeplake.load("hub://activeloop/lsp-test")


# image = ds.images[rando].numpy()
# groundtruth = ds.keypoints[rando].numpy()

def preprocess_dataset(i):
    image = ds.images[i].numpy()
    groundtruth = ds.keypoints[i].numpy()
    groundtruth = groundtruth.astype(np.float32)
    groundtruth /= 1.75
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image, groundtruth


# TODO this proves that the model output doesnt scale with width
# image = cv2.imread('/home/andreas/PycharmProjects/pythonProject2/Old/Frameworks/footage/test_image5.jpg')
# groundtruth = np.random.rand(14, 3) * np.array([image.shape[1], image.shape[0],1])

yoloBench = YOLObench()
mediapipeObject = Mediapipe()
lwopenpose = LWOpenpose()

for i in rando:
    print(f'Image {i}')
    image, groundtruth = preprocess_dataset(i)
    keypoints, visibility, padded_image, groundtruth = Postprocessing.openpose(openpose, image, groundtruth, [368, 432])
    openpose.infer_image(padded_image, groundtruth, keypoints, False)
openpose.drawGraphs()


for i in rando:
    print(f'Image {i}')
    image, groundtruth = preprocess_dataset(i)
    keypoints, visibility, padded_image, groundtruth = Postprocessing.movenet(movenet, image, groundtruth, [192, 192])
    movenet.infer_image(padded_image, groundtruth, keypoints, False)
movenet.drawGraphs()

for i in rando:
    print(f'Image {i}')
    image, groundtruth = preprocess_dataset(i)
    keypoints, visibility, padded_image, groundtruth = Postprocessing.blazepose(blazepose, image, groundtruth,
                                                                                [256, 256])
    blazepose.infer_image(padded_image, groundtruth, keypoints, False)
blazepose.drawGraphs()

for i in rando:
    print(f'Image {i}')
    image, groundtruth = preprocess_dataset(i)
    keypoints = lwopenpose.run_image(image)
    LWOpenPose.infer_image(image, groundtruth, keypoints, False)
LWOpenPose.drawGraphs()

for i in rando:
    print(f'Image {i}')
    image, groundtruth = preprocess_dataset(i)
    keypoints = DetectronPose.run(image)
    detectron.infer_image(image, groundtruth, keypoints, False)
detectron.drawGraphs()

for i in rando:
    print(f'Image {i}')
    image, groundtruth = preprocess_dataset(i)
    keypoints = mediapipeObject.run(image)
    mediapipe.infer_image(image, groundtruth, keypoints, False)
mediapipe.drawGraphs()

for i in rando:
    print(f'Image {i}')
    image, groundtruth = preprocess_dataset(i)
    keypoints = yoloBench.run(image)
    yolo.infer_image(image, groundtruth, keypoints, False)
yolo.drawGraphs()

# preds = posenet.get_preds_verbose(Preprocessing.posenet(image))
# keypoints, visibility = Postprocessing.posenet(preds[0],preds[1],image,8)
# posenet.infer_image(image, groundtruth, keypoints)
