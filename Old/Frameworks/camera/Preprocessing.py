import cv2
import tensorflow as tf
import numpy as np


def blazepose(image):
    #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = tf.image.resize_with_pad(np.expand_dims(image, axis=0),
                                     256,
                                     256).numpy()
    # image = tf.cast(image, tf.float32)
    image = image / 255.0
    return image


def movenet(image):

    copy = image.copy()
    #copy = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    copy = tf.image.resize_with_pad(image,
                                     192,
                                     192
                                     ).numpy()
    # image = tf.cast(image, tf.float32)
    # image = image * (2 / 255.0) - 1
    return copy


def openpose(image):
    #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = tf.image.resize_with_pad(image,
                                     368,
                                     432
                                     ).numpy()
    # image = tf.cast(image, tf.float32)
    return image


def posenet(image):
    #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = tf.image.resize_with_pad(np.expand_dims(image, axis=0),
                                     257,
                                     257).numpy()
    # image = tf.cast(image, tf.float32)
    image = (image - 127.5) / 127.5
    return image
