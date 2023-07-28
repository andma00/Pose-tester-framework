import cv2
import numpy as np
import Testing.fastposeTest as fastposeTest
import deeplake
import random
import tensorflow as tf

import Old.Frameworks.camera.Postprocessing as Postprocessing
import setup_models as models

from Testing.detectronPose import DetectronPose

sample_amount = 100
random.seed(1)
# rando = random.randrange(0, 1000)
#rando = [644]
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


# for i in rando:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints, visibility, padded_image, groundtruth = Postprocessing.openpose(models.openpose, image, groundtruth, [368, 432])
#     models.openpose.infer_image(padded_image, groundtruth, keypoints, False)
# models.openpose.drawGraphs()
#
# for i in rando:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints, visibility, padded_image, groundtruth = Postprocessing.movenet(models.movenet, image, groundtruth, [192, 192])
#     models.movenet.infer_image(padded_image, groundtruth, keypoints, False)
# models.movenet.drawGraphs()
#
for i in rando:
    print(f'Image {i}')
    image, groundtruth = preprocess_dataset(i)
    keypoints, visibility, padded_image, groundtruth = Postprocessing.blazepose(models.blazepose, image, groundtruth,
                                                                                [256, 256])
    models.blazepose.infer_image(padded_image, groundtruth, keypoints, True)
models.blazepose.drawGraphs()

# for i in rando:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = models.lwopenpose.run_image(image)
#     models.LWOpenPose.infer_image(image, groundtruth, keypoints, False)
# models.LWOpenPose.drawGraphs()

# for i in rando:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = DetectronPose.run(image)
#     models.detectron.infer_image(image, groundtruth, keypoints, False)
# models.detectron.drawGraphs()
#
# for i in rando:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = models.mediapipeObject.run(image)
#     models.mediapipe.infer_image(image, groundtruth, keypoints, False)
# models.mediapipe.drawGraphs()
#
# for i in rando:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = models.yoloBench.run(image)
#     models.yolo.infer_image(image, groundtruth, keypoints, False)
# models.yolo.drawGraphs()


# preds = posenet.get_preds_verbose(Preprocessing.posenet(image))
# keypoints, visibility = Postprocessing.posenet(preds[0],preds[1],image,8)
# posenet.infer_image(image, groundtruth, keypoints)
