
import setup_models as setup

FILENAME = f'{setup.dataset}'

models = [
    #setup.openpose,
    #setup.detectron,
    #setup.mediapipe,
    #setup.blazepose,
    #setup.movenet,
    #setup.yolo,
    #setup.lwopenpose,
    setup.densePose
]

showImage = True

if setup.dataset == 'LSP':
    for model in models:
        for i in setup.indices:
            print(f'Image {i}')
            image, groundtruth = setup.preprocess_dataset(i)
            keypoints, visibilities, image, groundtruth = model.preprocess(image, groundtruth, model.inputdimensions)
            model.infer_image(image, groundtruth, keypoints, showImage)
        model.drawGraphs(FILENAME)
elif setup.dataset == 'MOCAP':
    for subject in range(len(setup.MotionCapture.subjects) - 1):
        for model in models:
            for i in setup.MotionCapture.indices:
                print(f'Image {i}')
                image, groundtruth = setup.preprocess_dataset(i)
                keypoints, visibilities, image, groundtruth = model.preprocess(image, groundtruth,
                                                                               model.inputdimensions)
                model.infer_image(image, groundtruth, keypoints, showImage)
            model.drawGraphs(FILENAME)
        setup.MotionCapture.iterateSubjects()
