import time
from abc import abstractmethod

import numpy as np
import pandas as pd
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
        self.hwmonitor = HWMonitor(self.modelname)

        print(f'Dataset Order for {self.modelname}: {self.DATASET_ORDER}')
        print(f'Model Order for {self.modelname}: {self.MODEL_ORDER}')

    def reset_map(self):
        self.current_oks = np.empty((0, self.iouthresholds.shape[0]))
        self.ap = np.empty((0, self.iouthresholds.shape[0]))
    def get_preds(self, image):

        # cast to float32
        image = np.expand_dims(image, axis=0)
        image = tf.cast(image, dtype=tf.float32)
        # Setup input and output
        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()
        #print(f"input_details: {input_details}")
        #print(f"output_details: {output_details}")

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

    #def precision_recall(self, groundtruth, predictions, threshold, image_size):

    def predict(self, image):
        predictions = self.get_preds(image)
        return predictions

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

    def infer_image(self, img, groundtruth, keypoints, draw):

        image = img.copy()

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
        current_oks = self.calculate_oks(ordered_groundtruth, ordered_kpts, scale, ordered_sigmas, image)
        #visibility = np.ones(len(ordered_kpts))
        #current_oks = self.oks(ordered_groundtruth, ordered_kpts, visibility, image, ordered_sigmas)
        #print(f"OKS: {current_oks}")

        # get average precision from oks :
        # vs tack to vertically stack
        self.current_oks = np.vstack((self.current_oks, current_oks > self.iouthresholds)).astype(int)
        self.ap = np.vstack((self.ap, self.getAveragePrecision()))

        # match length of groundtruth to predictions
        if draw:
            normalized_keypoints = self.ToImageSpace(width, height, keypoints)
            self.drawKeypoints(groundtruth,image, normalized_keypoints)
            # show current accuracy :
            # text bottom right corner :
            #cv2.putText(image, f"mAP: {self.getMeanAveragePrecision() * 100:.2f}", (width - 100, height - 10),
             #           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.imshow(f"Model:{self.modelname} ", image)
            if cv2.waitKey(0) & 0xFF == ord('q'):
                return False
        #cv2.destroyAllWindows()

    def infer_video(self, video):
        cap = cv2.VideoCapture(video)
        currentframe = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if ret:
                startTime = time.time()
                self.get_preds(tf.image.resize_with_pad(frame, self.inputdimensions[0], self.inputdimensions[1]))

                endTime = time.time()
                self.hwmonitor.frameTimes.append(endTime - startTime)
                if (self.hwmonitor.getAverageFrameTime() > self.hwmonitor.timeout) :
                    print(f"{self.modelname} : Frame time too high, exiting")
                    break
                self.hwmonitor.run()

                #cv2.imshow("frame", frame)
                currentframe += 1
                print(f'Frame {currentframe} : {endTime - startTime}')

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                break

        cap.release()

    # Percentage of Correct Keypoints (PCKh)
    def calculate_pckh(self,gt_keypoints, predicted_keypoints, threshold, image_size):
        """
        Calculate the Percentage of Correct Keypoints (PCKh) metric.

        Args:
            gt_keypoints (numpy.ndarray): Ground truth keypoints, shape (num_keypoints, 2).
            predicted_keypoints (numpy.ndarray): Predicted keypoints, shape (num_keypoints, 2).
            threshold (float): Threshold distance for correctness evaluation.
            image_size (tuple): Tuple containing the height and width of the image.

        Returns:
            float: PCKh score.
        """
        assert gt_keypoints.shape == predicted_keypoints.shape, "Keypoints arrays must have the same shape"
        assert len(image_size) == 2, "Image size should be a tuple containing height and width"

        num_keypoints = gt_keypoints.shape[0]
        num_correct = 0

        for i in range(num_keypoints):
            gt_point = gt_keypoints[i]
            predicted_point = predicted_keypoints[i]

            # Calculate the distance between the ground truth and predicted keypoints
            distance = np.linalg.norm(gt_point - predicted_point)

            # Normalize the distance by the head size (diagonal of the image)
            normalized_distance = distance / np.sqrt(image_size[0] ** 2 + image_size[1] ** 2)

            if normalized_distance <= threshold:
                num_correct += 1

        pckh_score = num_correct / num_keypoints * 100.0
        return pckh_score

    # Object Keypoint Similarity (OKS)
    def calculate_oks(self, groundtruth, predictions, scale, sigmas, image):
        #groundtruth = self.FromImageSpace(image.shape[1], image.shape[0], groundtruth)
        predictions = self.ToImageSpace(image.shape[1], image.shape[0], predictions)
        #print(f"predictions: {predictions}")
        #print(f"groundtruth: {groundtruth}")
        #print(f"scale: {scale}")
        # Calculate squared Euclidean distance
        if len(groundtruth) == 0 or len(predictions) == 0:
            return 0.0
        d2 = np.sum((predictions - groundtruth) ** 2, axis=1)

        # Compute OKS for each keypoint
        oks = np.exp(-d2 / (2 * scale ** 2 * sigmas ** 2))

        # Return mean OKS over all keypoints
        return np.mean(oks)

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
    def drawGraphs(self,filename):
        # draw precision graph and mAP graph for every OKS threshold

        for i in range(len(self.iouthresholds)):
            plt.plot(self.ap[:, i], label=f"{self.iouthresholds[i]}: {(self.ap[-1, i]*100):.2f}")
        plt.title(f"AP for Model: {self.modelname} , mAP: {(self.getMeanAveragePrecision()*100):.2f}")
        plt.legend(loc="upper left",title="Average Precision")

        print(f"mAP: {self.getMeanAveragePrecision()*100} for Model: {self.modelname}")
        print(f"APs: {self.ap[-1,:]} for Model: {self.modelname}")
        plt.savefig(f"/home/andreas/PycharmProjects/pythonProject2/Result/AP_{self.modelname}_{filename}.png")
        plt.show()
        self.saveResultsCSV(filename)

    def saveResultsCSV(self,filename):
        # save results to csv
        df = pd.DataFrame(self.ap, columns=self.iouthresholds)
        df.to_csv(f"/home/andreas/PycharmProjects/pythonProject2/Result/AP_{self.modelname}_{filename}.csv", index=False)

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
            jointOrigin = tuple(predict_annotation[model_edge[0]])
            cv2.line(image,
                     predict_annotation[model_edge[0]],
                     predict_annotation[model_edge[1]],
                     (0, 255, 0),
                     thickness=1)
            # joint name :
            name = self.PARSE_MODEL[model_edge[0]]
            cv2.putText(image, str(name), jointOrigin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            #cv2.putText(image, str(model_edge[0]), jointOrigin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        #         cv2.putText(image, str(model_edge[1]), jointTarget, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    @abstractmethod
    def preprocess(self,image,groundtruth,imagedimensions):
        pass




