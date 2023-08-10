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
        self.iouthresholds = np.array(range(50, 100, 5)) / 100
        # array of shape ( ,3)
        self.current_oks = np.empty((0, self.iouthresholds.shape[0]))
        self.ap = np.empty((0, self.iouthresholds.shape[0]))
        # self.DATASET_ORDER = None
        # self.MODEL_ORDER = None
        self.DATASET_ORDER = [i for i, kp in enumerate(self.PARSE_DATASET) if kp in self.PARSE_MODEL]
        self.MODEL_ORDER = self.reorder(self.PARSE_DATASET, self.PARSE_MODEL)
        self.VALID_DATASET_EDGES = [edge for edge in self.DATASET_EDGES if edge[0] in self.DATASET_ORDER and edge[1] in self.DATASET_ORDER]
        self.VALID_MODEL_EDGES = [edge for edge in self.MODEL_EDGES if edge[0] in self.MODEL_ORDER and edge[1] in self.MODEL_ORDER]

        print(f'Dataset Order for {self.modelname}: {self.DATASET_ORDER}')
        print(f'Model Order for {self.modelname}: {self.MODEL_ORDER}')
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

    def reorder(self,dataset,modelset):
        """
        Remove keypoints from lsp_pose not present in MOVENET and reorder them to match MOVENET's order.

        Args:
        - lsp_pose: list of keypoints in the order defined by LSP.

        Returns:
        - A new list of keypoints reordered to match MOVENET's order.
        """

        # Indices of keypoints in LSP that are also present in MOVENET
        valid_indices = [i for i, kp in enumerate(dataset) if kp in modelset]

        # Reorder using these indices
        reordered_indices = []
        for i in valid_indices:
            reordered_indices.append(modelset.index(dataset[i]))

        return reordered_indices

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

    def getAveragePrecision(self):
        return np.average(self.current_oks, axis=0)

    def infer_image(self, image, groundtruth, keypoints, draw):

        image = np.squeeze(image)
        image = image / 255.0
        width = image.shape[1]
        height = image.shape[0]

        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # only need to do this once

        groundtruth = groundtruth[:, :2]
        sigmas = np.array(self.DEVIATION_SIGMAS)

        ordered_kpts = keypoints[self.MODEL_ORDER]
        ordered_groundtruth = groundtruth[self.DATASET_ORDER]
        ordered_sigmas = sigmas[self.DATASET_ORDER]

        # oks = self.oks(groundtruth_normalized, ordered_kpts, visibility, image, sigmas)
        #scale = self.calcScale(ordered_groundtruth[:, 0], ordered_groundtruth[:, 1],image)
        scale = np.sqrt(width * height)
        current_oks = self.oksAlt(ordered_groundtruth, ordered_kpts, scale, ordered_sigmas,image)
        visibility = np.ones(len(ordered_kpts))
        #current_oks = self.oks(ordered_groundtruth, ordered_kpts, visibility, image, ordered_sigmas)
        print(f"OKS: {current_oks}")

        # get average precision from oks :
        # vs tack to vertically stack
        self.current_oks = np.vstack((self.current_oks, current_oks > self.iouthresholds)).astype(int)
        self.ap = np.vstack((self.ap, self.getAveragePrecision()))

        # match length of groundtruth to predictions
        if draw:
            normalized_keypoints = self.ToImageSpace(width, height, keypoints)
            self.drawKeypoints(groundtruth,image, normalized_keypoints)
            cv2.imshow(f"Model:{self.modelname} ", image)
            if cv2.waitKey(0) & 0xFF == ord('q'):
                return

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
    def oksAlt(self, groundtruth,predictions,  scale, sigmas, image):
        #groundtruth = self.FromImageSpace(image.shape[1], image.shape[0], groundtruth)
        predictions = self.ToImageSpace(image.shape[1], image.shape[0], predictions)
        print(f"predictions: {predictions}")
        print(f"groundtruth: {groundtruth}")
        #print(f"scale: {scale}")
        # Calculate squared Euclidean distance
        if len(groundtruth) == 0 or len(predictions) == 0:
            return 0.0
        d2 = np.sum((predictions - groundtruth) ** 2, axis=1)

        # Compute OKS for each keypoint
        oks = np.exp(-d2 / (2 * scale ** 2 * sigmas ** 2))

        # Return mean OKS over all keypoints
        return np.mean(oks)

    def oks(self, gt, pt, visibility, image, deviation_constants):

        gt = self.FromImageSpace(image.shape[1], image.shape[0], gt)
        #pt = self.ToImageSpace(image.shape[1], image.shape[0], pt)
        if len(gt) == 0 or len(pt) == 0:
            return 0.0
        #print(f"gt: {gt}")
        #print(f"pt: {pt}")
        # ptXMin, ptYMin, ptXMax, ptYMax = pt[:, 0].min(), pt[:, 1].min(), pt[:, 0].max(), pt[:, 1].max()
        # bbox = np.array([ptXMin,ptYMin,ptXMax,ptYMax]).astype(int)
        # # draw bounding box around keypoints
        # self.drawBoundingBox(image, bbox)

        #visibility = np.array(np.ones(len(visibility)))

        KAPPA = deviation_constants
        SCALE = self.calcScale(gt[:, 0], gt[:, 1], image)

        # Compute the L2/Euclidean Distance
        distances = np.linalg.norm(pt - gt, axis=-1)
        print(f"distances: {distances}")
        # Compute the exponential part of the equation
        exp_vector = np.exp(-(distances ** 2) / (2 * (SCALE ** 2) * (KAPPA ** 2)))
        # The numerator expression
        # dot so to add the exponent part of the formula depending on visibility
        numerator = np.dot(exp_vector, visibility.astype(bool).astype(int))
        # The denominator expression
        denominator = np.sum(visibility.astype(bool).astype(int))

        return numerator / denominator

    def calcScale(self, x, y, image):
        #imageArea = image.shape[0] * image.shape[1]

        widthAbs = x.max() - x.min()
        heightAbs = y.max() - y.min()

        bbox = np.array([x.min(), y.min(), x.max(), y.max()]).astype(int)
        self.drawBoundingBox(image, bbox)

        area = widthAbs * heightAbs
        return np.sqrt(area)

    def getMeanAveragePrecision(self):
        return np.mean(self.ap[-1, :])
    def drawGraphs(self):
        # draw precision graph and mAP graph for every OKS threshold

        for i in range(len(self.iouthresholds)):
            plt.plot(self.ap[:, i], label=f"{self.iouthresholds[i]}: {(self.ap[-1, i]*100):.2f}")
        plt.title(f"AP for Model: {self.modelname} , mAP: {(self.getMeanAveragePrecision()*100):.2f}")
        plt.legend(loc="upper left",title="Average Precision")
        plt.savefig(f"AP_{self.modelname}.png")
        plt.show()

        # for i in range(len(self.iouthresholds)):
        #     plt.plot(self.precision[:, i], label=f"OKS {self.iouthresholds[i]}")
        # plt.title(f"Precision for Model: {self.modelname}")
        # plt.legend()
        # plt.savefig(f"oks_{self.modelname}.png")
        # plt.show()
        print(f"mAP: {self.getMeanAveragePrecision()*100} for Model: {self.modelname}")
        print(f"APs: {self.ap[-1,:]} for Model: {self.modelname}")

    def drawBoundingBox(self, image, bbox):
        cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 255), thickness=1)


    def drawKeypoints(self, gt, image, pt):
        # Convert to int for drawing on the image
        groundtruth_annotation = gt.astype(int)
        predict_annotation = pt.astype(int)
        # draw edges
        for dataset_edge in self.VALID_DATASET_EDGES:
            # Draw groundtruth keypoints connections in blue
            cv2.line(image,
                     groundtruth_annotation[dataset_edge[0]],
                     groundtruth_annotation[dataset_edge[1]],
                     (255, 0, 0),
                     thickness=1)
            # Check if edge is valid for predictions
        # draw points :
        for model_edge in self.VALID_MODEL_EDGES:
            # Draw groundtruth keypoints connections in blue
            cv2.line(image,
                     predict_annotation[model_edge[0]],
                     predict_annotation[model_edge[1]],
                     (0, 255, 0),
                     thickness=1)
        #         cv2.putText(image, str(model_edge[0]), jointOrigin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        #         cv2.putText(image, str(model_edge[1]), jointTarget, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)





