import random

from setup_models import Setup
setup = Setup('MOCAP')
setup.setup_models()

FILENAME = f'{setup.dataset}'
showImage = False
indices = [0]

if setup.dataset == 'LSP':
    sample_amount = 250
    indices = random.sample(range(0, 999), sample_amount)

for subject in setup.SUBJECTS if setup.dataset == 'MOCAP' else ['']:
    if setup.dataset == 'MOCAP':
        setup.MotionCapture.load_video(subject)
        framestep = 2
        indices = range(0,setup.MotionCapture.maxFrames-1, framestep)

    for model in setup.models:
        for i in indices:
            print(f'Image {i}')
            image, groundtruth = setup.preprocess_dataset(i)
            keypoints, visibilities, image, groundtruth = model.preprocess(image, groundtruth, model.inputdimensions)
            model.infer_image(image, groundtruth, keypoints, showImage)
        model.drawGraphs(FILENAME)

if setup.dataset == 'MOCAP':
    setup.MotionCapture.stop()
