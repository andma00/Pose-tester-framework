
---

# Pose Estimation Model Testing Framework

This project contains a testing framework for evaluating the performance, accuracy, and robustness of various pose estimation models. The following pose estimation models are included in this framework:

- Movenet : https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/3
- BlazePose : https://github.com/PINTO0309/PINTO_model_zoo/tree/main/053_BlazePose
- MediaPipe :https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
- OpenPose : https://github.com/tucan9389/PoseEstimation-TFLiteSwift/tree/master/PoseEstimation-TFLiteSwift/OpenPose
- YOLOv8 : https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n-pose.pt
- Detectron  : https://github.com/facebookresearch/detectron2/blob/main/configs/COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml
- Lightweight OpenPose : https://docs.openvino.ai/2023.1/omz_demos_human_pose_estimation_demo_cpp.html#doxid-omz-demos-human-pose-estimation-demo-cpp

## System Requirements

To run this project, you should meet the following system specifications:

- Processor: Intel® Core™ i5-10210U
- GPU: None
- RAM: 16 GB
- Operating System: Ubuntu 22.04
- Python Version: 3.11.4

## Installation

Follow these steps to set up and run the project:

1. Install the required dependencies by running the following command:

   ```bash
   pip install -r requirements.txt
   ```

2. Run "run_accuracy_benchmarks.py" to evaluate the accuracy of the models. This will calculate the mean average precision (mAP) for each model.

   ```bash
   python run_accuracy_benchmarks.py
   ```

3. Run "run_performance_benchmarks.py" to evaluate the performance of the models. This includes measuring CPU usage, RAM usage, and latency in milliseconds.

   ```bash
   python run_performance_benchmarks.py
   ```

4. Run "run_robustness_benchmarks.py" to evaluate the robustness of the models. This includes the mAP in regards to the noise resistance of the models.

   ```bash
   python run_robustness_benchmarks.py
   ```

## Contributors

- Ma, A
- Waldow , K

## License

This project is licensed under the [CC BY 4.0] License - see the LICENSE.md file for details.

---


German / Deutsch
---

# Testframework für Pose Estimation Modelle

Dieses Projekt enthält ein Testframework zur Bewertung der Leistung, Genauigkeit und Robustheit verschiedener Pose Estimation Modelle. Folgende Pose Estimation Modelle sind in diesem Framework enthalten:

- Movenet : https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/3
- BlazePose : https://github.com/PINTO0309/PINTO_model_zoo/tree/main/053_BlazePose
- MediaPipe :https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
- OpenPose : https://github.com/tucan9389/PoseEstimation-TFLiteSwift/tree/master/PoseEstimation-TFLiteSwift/OpenPose
- YOLOv8 : https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n-pose.pt
- Detectron  : https://github.com/facebookresearch/detectron2/blob/main/configs/COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml
- Lightweight OpenPose : https://docs.openvino.ai/2023.1/omz_demos_human_pose_estimation_demo_cpp.html#doxid-omz-demos-human-pose-estimation-demo-cpp

## Systemanforderungen

Um dieses Projekt auszuführen, sollten Sie folgende Systemanforderungen erfüllen:

- Prozessor: Intel® Core™ i5-10210U
- GPU: Keine
- RAM: 16 GB
- Betriebssystem: Ubuntu 22.04
- Python-Version: 3.11.4

## Installation

Befolgen Sie diese Schritte, um das Projekt einzurichten und auszuführen:

1. Installieren Sie die erforderlichen Abhängigkeiten, indem Sie den folgenden Befehl ausführen:

   ```bash
   pip install -r requirements.txt
   ```

2. Führen Sie "run_accuracy_benchmarks.py" aus, um die Genauigkeit der Modelle zu bewerten. Dies berechnet den Durchschnittlichen mittleren Präzisionswert (mAP) für jedes Modell.

   ```bash
   python run_accuracy_benchmarks.py
   ```

3. Führen Sie "run_performance_benchmarks.py" aus, um die Leistung der Modelle zu bewerten. Dies beinhaltet die Messung der CPU-Auslastung, RAM-Auslastung und Latenz in Millisekunden.

   ```bash
   python run_performance_benchmarks.py
   ```

4. Führen Sie "run_robustness_benchmarks.py" aus, um die Robustheit der Modelle zu bewerten. Dies beinhaltet die Messung der mAP in Bezug auf die Störresistenz der Modelle.

   ```bash
   python run_robustness_benchmarks.py
   ```

## Mitwirkende

- Ma, A
- Waldow , K

## Lizenz
Dieses Projekt steht unter der [CC BY 4.0] Lizenz - Details finden Sie in der LICENSE.md Datei.

---
