import setup_models as setup
from RobustnessBenchmark import ImageJitter

FILENAME = f'{setup.dataset}'

#TODO LWPOSE and DETECTRON

models = [
    setup.movenet,
    setup.blazepose,
    setup.mediapipe,
    setup.openpose,
    setup.yolo,
    #setup.detectron,
    #setup.LWOpenPose
]

Intensity = {
    #"low" : 1.5,
    #"medium" : 1.75,
    "high" : 2
}
# TODO run baseline with framestep 10
TESTS = [
    #'baseline'
    'gaussian_noise',
    'blur',
    #'resolution',
    'resolution_no_upsample',
    'brighter',
    'darker',
    'more_contrast',
    'less_contrast',
]

if setup.dataset == 'LSP':
    for IntensityLabel, Intensity in Intensity.items():
        for test in TESTS:
            robustnessBenchmark = ImageJitter(Intensity, test)
            for model in models:
                for i in setup.indices:
                    print(f'Image {i}')
                    image, groundtruth = setup.preprocess_dataset(i)
                    keypoints, visibilities, image, groundtruth = model.preprocess(image, groundtruth, model.inputdimensions)
                    image = robustnessBenchmark.run(image)
                    model.infer_image(image, groundtruth, keypoints, False)
                model.drawGraphs(FILENAME + f'_robustness_{test}_{IntensityLabel}')

elif setup.dataset == 'MOCAP':
    for IntensityLabel, Intensity in Intensity.items():
        for test in TESTS:
            robustnessBenchmark = ImageJitter(Intensity, test)
            #TODO maybe add all subjects :
            #for subject in range(len(setup.MotionCapture.subjects) - 1):
            for model in models:
                for i in setup.MotionCapture.indices:
                    print(f'I : {i} S : {0} M : {model} T : {test} I : {IntensityLabel}')
                    image, groundtruth = setup.preprocess_dataset(i)
                    keypoints, visibilities, image, groundtruth = model.preprocess(image, groundtruth,
                                                                                   model.inputdimensions)
                    image = robustnessBenchmark.run(image)
                    model.infer_image(image, groundtruth, keypoints, False)
                model.drawGraphs(FILENAME + f'_robustness_{test}_{IntensityLabel}')
            #setup.MotionCapture.iterateSubjects()
