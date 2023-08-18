
import setup_models as setup

FILENAME = f'{setup.dataset}'

models = [
    setup.openpose,
    setup.detectron,
    setup.mediapipe,
    setup.blazepose,
    setup.movenet,
    setup.yolo,
    setup.LWOpenPose
]

if setup.dataset == 'LSP':
    for model in models:
        for i in setup.indices:
            print(f'Image {i}')
            image, groundtruth = setup.preprocess_dataset(i)
            keypoints, visibilities, image, groundtruth = model.preprocess(image, groundtruth, model.inputdimensions)
            model.infer_image(image, groundtruth, keypoints, False)
        model.drawGraphs(FILENAME)
elif setup.dataset == 'MOCAP':
    for subject in range(len(setup.MotionCapture.subjects) - 1):
        for model in models:
            for i in setup.MotionCapture.indices:
                print(f'Image {i}')
                image, groundtruth = setup.preprocess_dataset(i)
                keypoints, visibilities, image, groundtruth = model.preprocess(image, groundtruth,
                                                                               model.inputdimensions)
                model.infer_image(image, groundtruth, keypoints, False)
            model.drawGraphs(FILENAME)
        setup.MotionCapture.iterateSubjects()

# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = models.lwopenpose.run_image(image)
#     models.LWOpenPose.infer_image(image, groundtruth, keypoints, False)
# models.LWOpenPose.drawGraphs()
# models.LWOpenPose.savePlot(FILENAME)
# models.LWOpenPose.saveResultsCSV(FILENAME)
#
# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = models.detectronPose.run(image)
#     print(keypoints.shape)
#     models.detectron.infer_image(image, groundtruth, keypoints, False)
# models.detectron.drawGraphs()
# models.detectron.savePlot(FILENAME)
# models.detectron.saveResultsCSV(FILENAME)
#
# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = models.mediapipeObject.run(image)
#     if np.sum(keypoints) <= 0:
#         print(f'No humans detected in image {i}')
#     models.mediapipe.infer_image(image, groundtruth, keypoints, False)
# models.mediapipe.drawGraphs()
# models.mediapipe.savePlot(FILENAME)
# models.mediapipe.saveResultsCSV(FILENAME)
#
# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = models.yoloBench.run(image)
#     models.yolo.infer_image(image, groundtruth, keypoints, False)
# models.yolo.drawGraphs()
# models.yolo.savePlot(FILENAME)
# models.yolo.saveResultsCSV(FILENAME)
#
# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints, visibility, padded_image, groundtruth = Postprocessing.movenet(models.movenet, image, groundtruth,
#                                                                               [192, 192])
#     models.movenet.infer_image(padded_image, groundtruth, keypoints, False)
# models.movenet.drawGraphs()
# models.movenet.savePlot(FILENAME)
# models.movenet.saveResultsCSV(FILENAME)
#
# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints, visibility, padded_image, groundtruth = Postprocessing.openpose(models.openpose, image, groundtruth,
#                                                                                [368, 432])
#     models.openpose.infer_image(padded_image, groundtruth, keypoints, False)
# models.openpose.drawGraphs()
# models.openpose.savePlot(FILENAME)
# models.openpose.saveResultsCSV(FILENAME)
#
# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints, visibility, padded_image, groundtruth = Postprocessing.blazepose(models.blazepose, image,
#                                                                                 groundtruth,
#                                                                                 [256, 256])
#     models.blazepose.infer_image(padded_image, groundtruth, keypoints, False)
# models.blazepose.drawGraphs()
# models.blazepose.savePlot(FILENAME)
# models.blazepose.saveResultsCSV(FILENAME)
#
# preds = posenet.get_preds_verbose(Preprocessing.posenet(image))
# keypoints, visibility = Postprocessing.posenet(preds[0],preds[1],image,8)
# posenet.infer_image(image, groundtruth, keypoints)
