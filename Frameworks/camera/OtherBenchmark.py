import os
import numpy as np
import tensorflow as tf
import cv2

from Frameworks.camera import Constants


class OtherBenchmark:
    def __init__(self, modelname='', modelpath='', inputdimensions=None, outputShape=None, edgeDict=None):
        self.ITERATIONS = 60
        self.modelname = modelname
        self.inputdimensions = inputdimensions
        self.modelpath = modelpath
        self.interpreter = tf.lite.Interpreter(model_path=self.modelpath)
        self.interpreter.allocate_tensors()
        self.outputShape = outputShape
        self.frameTimes = []
        self.POSE_PAIRS = Constants.BLAZEPOSE_EDGES
        # TODO this is only for blazepose
        self.DATASET_PAIRS = Constants.LSP_EDGES
        self.MODEL_PAIRS =  Constants.BLAZEPOSE_EDGES
        # self.PARSE_MODEL = Constants.BLAZEPOSE
        self.PARSE_DATASET = Constants.LSP

        self.DEVIATION_SIGMAS = Constants.LSP_DEVIATION

    def get_preds(self, image):
        input_image = tf.cast(image, dtype=tf.float32)
        input_image /= 256.0

        # Setup input and output
        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()

        # Make predictions
        self.interpreter.set_tensor(input_details[0]['index'], np.array(input_image))
        keypoints_with_scores = None
        self.interpreter.invoke()
        keypoints_with_scores = self.interpreter.get_tensor(output_details[0]['index'])
        keypoints_with_scores = tf.reshape(keypoints_with_scores, output_details[0]['shape'])
        return keypoints_with_scores

    def reorder(self, source, target, result):

        newOrder = []
        for i in range(len(target)):
            if target[i] in source:
                newOrder.append(source.index(target[i]))
        # reorder result according to newOrder
        newOrder = np.array(newOrder)
        return result[newOrder]


    def convert_preds_to_xy(self, preds, image):

        width = image.shape[1]
        height = image.shape[0]
        kpts = []
        # We get the predictions with the shape (1,195) and take each 5th and every 5th with offset of 1 value and pair
        # the xy together in a kpts list
        # BUG xy is very high ??
        temp = preds[0]

        for x, y in zip(temp[::5], temp[1::5]):
            # print((x, y))
            kpts.append(((x / 256.0) * width, (y / 256.0) * height))
        return np.array(kpts)


    def infer_image(self, image, groundtruth):

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_resize = tf.image.resize_with_pad(np.expand_dims(image, axis=0),
                                              self.inputdimensions[0],
                                              self.inputdimensions[1]).numpy()
        predictions = self.get_preds(img_resize)
        # compare AP for visibility
        # TODO convert keypoint coord space to image coord space

        groundtruth_normalized = groundtruth[:, :2].astype(float)

        kpts = self.convert_preds_to_xy(predictions, image)

        ordered_kpts = self.reorder(Constants.BLAZEPOSE, Constants.LSP, kpts)

        # get visibility from groundtruth
        visibility = groundtruth[:, 2]
        # print(f"After transform: {ordered_kpts}")


        groundtruth_normalized /= 1.75

        amount_keypoints = len(self.PARSE_DATASET)

        ordered_kpts = ordered_kpts[:amount_keypoints]
        groundtruth_normalized = groundtruth_normalized[:amount_keypoints]
        visibility = visibility[:amount_keypoints]

        oks = self.oks(groundtruth_normalized, ordered_kpts, visibility, image, self.DEVIATION_SIGMAS)
        # oks = self.oks_alt(groundtruth_normalized, ordered_kpts,self.DEVIATION_SIGMAS)
        # oks = self.oks(groundtruth_normalized, groundtruth_normalized, visibility, image, self.DEVIATION_SIGMAS)
        # x = groundtruth_normalized[:, 0]
        # y = groundtruth_normalized[:, 1]
        # widthAbs = x.max() - x.min()
        # heightAbs = y.max() - y.min()
        # area = widthAbs * heightAbs
        # oks = self.coco_oks(groundtruth_normalized, ordered_kpts, 0.5, visibility, area)
        print(f"OKS: {oks}")

        # match length of groundtruth to predictions

        groundtruth_annotation = groundtruth_normalized.astype(int)
        predict_annotation = ordered_kpts.astype(int)

        for i in range(amount_keypoints):
            truth_pair = self.DATASET_PAIRS[i]

            if truth_pair[0] >= amount_keypoints or truth_pair[1] >= amount_keypoints:
                print(f"Groundtruth keypoint pair omitted: {truth_pair}")
                break
            else:
                # Groundtruth is blue
                cv2.line(image, groundtruth_annotation[truth_pair[0]], groundtruth_annotation[truth_pair[1]],
                         (255, 0, 0),
                         thickness=1)

            model_pair = self.DATASET_PAIRS[i]

            if model_pair[0] >= amount_keypoints or model_pair[1] >= amount_keypoints:
                print(f"Predicted keypoint pair omitted: {model_pair}")
            else:
                # bgr
                # Prediction is green
                cv2.line(image, predict_annotation[model_pair[0]], predict_annotation[model_pair[1]], (0, 255, 0),
                         thickness=1)

        # for idx , point in enumerate(kpts):
        #     cv2.circle(img_resize , point, 2 , (0 , 0 , 255) , 2)
        #     cv2.putText(img_resize, "{}".format(idx), point, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0 , 255 ,0), 1, lineType=cv2.LINE_AA)
        # cv2.line(image, (x1, y1), (x2, y2), (0, 255, 0), thickness=line_thickness)

        print(image.shape)
        # cv2.imwrite('image.jpg', image)
        # self.drawBoundingBox(image, groundtruth)

        cv2.imshow('Inference Image', image)
        cv2.waitKey(0)

    def run_benchmark(self, image):
        self.infer_image(image)

    # Object Keypoint Similarity (OKS)
    def oks(self, gt, pt, visibility, image, deviation_constants):

        # visibility = np.clip(visibility, 0, 1)
        # apply sigmoid to visibility :
        # visibility = 1 / (1 + np.exp(-visibility))
        visibility = np.array(np.ones(len(visibility)))
        print(f"Visibility: {visibility}")

        # normalize groundtruth by image dimensions

        # deviation constants for keypoints

        KAPPA = deviation_constants
        # The object scale
        # You might need a dynamic value for the object scale
        SCALE = self.calcScale(gt[:, 0], gt[:, 1], image)
        print(f"Scale: {SCALE}")

        # gt[:, 1] /= image.shape[0]
        # gt[:, 0] /= image.shape[1]
        # pt[:, 1] /= image.shape[0]
        # pt[:, 0] /= image.shape[1]

        # Compute the L2/Euclidean Distance
        distances = np.linalg.norm(pt - gt, axis=-1)
        print(f"Distances: {distances}")
        # Compute the exponential part of the equation
        exp_vector = np.exp(-(distances ** 2) / (2 * (SCALE ** 2) * (KAPPA ** 2)))
        print(f"Exp Vector: {exp_vector}")
        # The numerator expression
        # dot so to add the exponent part of the formula depending on visibility
        numerator = np.dot(exp_vector, visibility.astype(bool).astype(int))
        print(f"Numerator: {numerator}")
        # The denominator expression
        denominator = np.sum(visibility.astype(bool).astype(int))
        print(f"Denominator: {denominator}")

        return numerator / denominator

    def calcScale(self, x, y, image):
        imageArea = image.shape[0] * image.shape[1]
        widthAbs = x.max() - x.min()
        heightAbs = y.max() - y.min()
        bbox = np.array([x.min(), y.min(), x.max(), y.max()]).astype(int)
        # draw bounding box around keypoints
        #self.drawBoundingBox(image, bbox)

        print(f"width : {widthAbs}")
        print(f"height : {heightAbs}")
        # return area of bounding box divided by image area
        return (widthAbs * heightAbs) / imageArea

    def drawBoundingBox(self, image, bbox):
        cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 255), thickness=1)

    def oks_alt(self,gt,pt,deviation_sigmas):
        """
         Calculate object keypoint similarity between ground truth keypoints and predicted keypoints.
         """
        # Calculate pairwise Euclidean distances between all ground truth and predicted keypoints
        gt_keypoints = np.array(gt)
        pred_keypoints = np.array(pt)
        distances = np.linalg.norm(gt_keypoints[:, None] - pred_keypoints[None, :], axis=-1)

        # Calculate object keypoint similarity for each ground truth keypoint
        oks = []
        for i in range(len(gt_keypoints)):
            # Calculate the maximum overlap between the ground truth keypoint and all predicted keypoints
            max_overlap = 0
            for j in range(len(pred_keypoints)):
                overlap = np.exp(-distances[i, j] ** 2 / (2 * deviation_sigmas[j] ** 2))
                max_overlap = max(max_overlap, overlap)

            # Add the maximum overlap to the list of object keypoint similarities
            oks.append(max_overlap)

        # Calculate the mean object keypoint similarity across all ground truth keypoints
        mean_oks = np.mean(oks)

        return mean_oks