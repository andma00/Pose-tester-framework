from ultralytics import YOLO
def run(image):
    model = YOLO('yolov8n-pose.pt')  # load an official model
    results = model(image)  # predict on an image
    keypoints = results[0].keypoints

    return keypoints.xyn[0].numpy()
