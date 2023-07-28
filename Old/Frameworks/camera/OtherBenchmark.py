import numpy as np
import tensorflow as tf
import cv2
from matplotlib import pyplot as plt

from Old.Frameworks.camera.Benchmark import HWMonitor
from Testing.Stopwatch import Stopwatch


class OtherBenchmark:
    def __init__(self, modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                 datasetparse, deviationsigmas):
        self.ITERATIONS = 60
        self.modelname = modelname
        self.inputdimensions = inputdimensions
        self.modelpath = modelpath
        if modelpath != '':
            self.interpreter = tf.lite.Interpreter(model_path=self.modelpath)
            self.interpreter.allocate_tensors()
        self.outputShape = outputShape
        self.frameTimes = []
        self.MODEL_EDGES = modeledges
        self.DATASET_EDGES = datasetedges
        self.PARSE_MODEL = modelparse
        self.PARSE_DATASET = datasetparse
        self.DEVIATION_SIGMAS = deviationsigmas
        self.oks_thresholds = np.array([0.05, 0.5, 0.95])
        # array of shape ( ,3)
        self.precision = np.empty((0, 3))
        self.map = np.empty((0, 3))

    def get_preds(self, image):

        # cast to float32
        image = np.expand_dims(image, axis=0)
        image = tf.cast(image, dtype=tf.float32)
        # Setup input and output
        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()

        # Make predictions
        self.interpreter.set_tensor(input_details[0]['index'], np.array(image))
        keypoints_with_scores = None
        self.interpreter.invoke()
        keypoints_with_scores = self.interpreter.get_tensor(output_details[0]['index'])
        keypoints_with_scores = tf.reshape(keypoints_with_scores, output_details[0]['shape'])
        return keypoints_with_scores

    def get_preds_verbose(self, image):

        # cast to float32
        image = tf.cast(image, dtype=tf.float32)
        # Setup input and output
        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()

        # Make predictions
        self.interpreter.set_tensor(input_details[0]['index'], np.array(image))
        outputs = []
        self.interpreter.invoke()
        # get all tensors of output_details :
        for i in range(len(output_details)):
            temp = self.interpreter.get_tensor(output_details[i]['index'])
            temp = tf.reshape(temp, output_details[i]['shape'])
            outputs.append(temp)
        return outputs

    def reorder(self, source, target, result):

        newOrder = []
        for i in range(len(target)):
            if target[i] in source:
                newOrder.append(source.index(target[i]))
        newOrder = np.array(newOrder)
        return result[newOrder]

    def predict(self, image):
        predictions = self.get_preds(image)
        return predictions

    def remove_negatives(self, keypoints):
        newIndices = []
        for i in range(len(keypoints)):
            if keypoints[i][0] > 0:
                newIndices.append(i)
        return newIndices

    def FromImageSpace(self, width, height, array):
        normalizedArray = array.copy()
        normalizedArray[:, 0] /= width
        normalizedArray[:, 1] /= height
        return normalizedArray

    def ToImageSpace(self, width, height, array):
        normalizedArray = array.copy()
        normalizedArray[:, 0] *= width
        normalizedArray[:, 1] *= height
        return normalizedArray

    def getMeanAveragePrecision(self):
        return np.mean(self.precision, axis=0)

    def infer_image(self, image, groundtruth, keypoints, draw):
        image = np.squeeze(image)
        image = image / 255.0
        width = image.shape[1]
        height = image.shape[0]

        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # compare AP for visibility
        # TODO convert keypoint coord space to image coord space

        ordered_kpts = self.reorder(self.PARSE_MODEL, self.PARSE_DATASET, keypoints)

        visibility = groundtruth[:, 2]
        groundtruth = groundtruth[:, :2]

        # groundtruth = self.ToImageSpace(width, height, groundtruth)

        amount_keypoints = len(self.PARSE_DATASET)

        ordered_kpts = ordered_kpts[:amount_keypoints]
        groundtruth_normalized = groundtruth[:amount_keypoints]
        # groundtruth_normalized = self.FromImageSpace(width, height, groundtruth_normalized)
        visibility = visibility[:amount_keypoints]

        newindices = self.remove_negatives(ordered_kpts)
        ordered_kpts = ordered_kpts[newindices]
        groundtruth_normalized = groundtruth_normalized[newindices]
        sigmas = np.array(self.DEVIATION_SIGMAS)
        sigmas = sigmas[newindices]
        visibility = visibility[newindices]

        # print(f"ordered keypoints: {ordered_kpts}")
        # print(f"groundtruth: {groundtruth_normalized}")

        oks = self.oks(groundtruth_normalized, ordered_kpts, visibility, image, sigmas)
        print(f"OKS: {oks}")

        # get average precision from oks :
        # vs tack to vertically stack
        self.precision = np.vstack((self.precision, oks > self.oks_thresholds)).astype(int)

        # match length of groundtruth to predictions
        if draw:
            normalized_keypoints = self.ToImageSpace(width, height, ordered_kpts)
            self.drawPose(groundtruth, image, normalized_keypoints, ordered_kpts)

        self.map = np.vstack((self.map, self.getMeanAveragePrecision()))

    def infer_video(self, video):
        cap = cv2.VideoCapture(video)
        stopwatch = Stopwatch(self.modelname)
        hwmonitor = HWMonitor(self.modelname)
        while cap.isOpened():
            ret, frame = cap.read()
            if ret:
                stopwatch.start()
                hwmonitor.run()
                self.get_preds(tf.image.resize_with_pad(frame, self.inputdimensions[0], self.inputdimensions[1]))
                stopwatch.stop()
                cv2.putText(frame, str(int(stopwatch.getcurrentLatency() * 1000)), (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 0, 255), 2)
                cv2.imshow("frame", frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                break
        cap.release()
        stopwatch.evaluate()
        hwmonitor.evaluate()

    # Object Keypoint Similarity (OKS)
    def oks(self, gt, pt, visibility, image, deviation_constants):

        gt = self.FromImageSpace(image.shape[1], image.shape[0], gt)
        if len(gt) == 0 or len(pt) == 0:
            return 0.0
        # ptXMin, ptYMin, ptXMax, ptYMax = pt[:, 0].min(), pt[:, 1].min(), pt[:, 0].max(), pt[:, 1].max()
        # bbox = np.array([ptXMin,ptYMin,ptXMax,ptYMax]).astype(int)
        # # draw bounding box around keypoints
        # self.drawBoundingBox(image, bbox)

        visibility = np.array(np.ones(len(visibility)))

        KAPPA = deviation_constants
        # The object scale
        # You might need a dynamic value for the object scale
        SCALE = self.calcScale(gt[:, 0], gt[:, 1], image)
        # print(f"Scale: {SCALE}")

        # Compute the L2/Euclidean Distance
        distances = np.linalg.norm(pt - gt, axis=-1)
        # print(f"Distances: {distances}")
        # Compute the exponential part of the equation
        exp_vector = np.exp(-(distances ** 2) / (2 * (SCALE ** 2) * (KAPPA ** 2)))
        # print(f"Exp Vector: {exp_vector}")
        # The numerator expression
        # dot so to add the exponent part of the formula depending on visibility
        numerator = np.dot(exp_vector, visibility.astype(bool).astype(int))
        # print(f"Numerator: {numerator}")
        # The denominator expression
        denominator = np.sum(visibility.astype(bool).astype(int))
        # print(f"Denominator: {denominator}")

        return numerator / denominator

    def calcScale(self, x, y, image):
        imageArea = image.shape[0] * image.shape[1]
        widthAbs = x.max() - x.min()
        heightAbs = y.max() - y.min()
        bbox = np.array([x.min(), y.min(), x.max(), y.max()]).astype(int)
        # draw bounding box around keypoints
        # self.drawBoundingBox(image, bbox)

        # print(f"width : {widthAbs}")
        # print(f"height : {heightAbs}")
        # return area of bounding box divided by image area
        return (widthAbs * image.shape[1] * heightAbs * image.shape[0]) / imageArea

    def drawGraphs(self):
        # draw precision graph and mAP graph for every OKS threshold
        # plt.figsize = (12, 8)
        for i in range(len(self.oks_thresholds)):
            plt.plot(self.map[:, i], label=f"mAP {self.oks_thresholds[i]}")
            plt.annotate(f"mAP {self.oks_thresholds[i]}: {self.map[-1, i]}",
                         xy=(0, 0)
                         , xytext=(i * 100, 10),
                         xycoords=('axes fraction', 'figure fraction'),
                         textcoords='offset points')
        plt.title(f"mAP for Model: {self.modelname}")
        plt.legend()
        plt.savefig(f"mAP_{self.modelname}.png")
        plt.show()

        for i in range(len(self.oks_thresholds)):
            plt.plot(self.precision[:, i], label=f"OKS {self.oks_thresholds[i]}")
        plt.title(f"Precision for Model: {self.modelname}")
        plt.legend()
        plt.savefig(f"oks_{self.modelname}.png")
        plt.show()

        print(f"mAP: {self.map} for Model: {self.modelname}")
        print(f"Precision: {self.precision} for Model: {self.modelname}")

    def drawBoundingBox(self, image, bbox):
        cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 255), thickness=1)

    def drawPose(self, groundtruth, image, normalized_keypoints, ordered_kpts):
        self.drawKeypoints(len(ordered_kpts), groundtruth, image, normalized_keypoints)
        cv2.imshow(f"Model:{self.modelname} ", image)
        cv2.waitKey(5)

    def drawKeypoints(self, amount_keypoints, groundtruth_normalized, image, ordered_kpts):
        groundtruth_annotation = groundtruth_normalized.astype(int)
        predict_annotation = ordered_kpts.astype(int)
        for i in range(amount_keypoints):
            truth_pair = self.DATASET_EDGES[i]

            if truth_pair[0] >= amount_keypoints or truth_pair[1] >= amount_keypoints:
                # print(f"Groundtruth keypoint pair omitted: {truth_pair}")
                break
            else:
                # Groundtruth is blue
                cv2.line(image, groundtruth_annotation[truth_pair[0]], groundtruth_annotation[truth_pair[1]],
                         (255, 0, 0),
                         thickness=1)

            model_pair = self.DATASET_EDGES[i]

            if model_pair[0] >= amount_keypoints or model_pair[1] >= amount_keypoints:
                print(f"Predicted keypoint pair omitted: {model_pair}")
            else:
                # bgr
                # Prediction is green
                jointOrigin = predict_annotation[model_pair[0]]
                jointTarget = predict_annotation[model_pair[1]]

                cv2.line(image, jointOrigin, jointTarget, (0, 255, 0),
                         thickness=1)
                # annotate keypoints :
                # cv2.putText(image, f"{model_pair[0]}", jointOrigin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                # cv2.putText(image, f"{model_pair[1]}", jointTarget, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                # print(f"joint origin {model_pair[0]} : {jointOrigin}")
                # print(f"joint target {model_pair[1]} : {jointTarget}")

    def drawPose(self, groundtruth, image, normalized_keypoints, ordered_kpts):
        self.drawKeypoints(len(ordered_kpts), groundtruth, image, normalized_keypoints)
        cv2.imshow(f"Model:{self.modelname} ", image)
        cv2.waitKey(0)
