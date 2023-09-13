import random

import numpy as np

from setup_models import Setup


DATASETS = [
    'MOCAP',
    'LSP'
]
for dataset in DATASETS:
    setup = Setup(dataset)
    setup.setup_models()
    FILENAME = f'{setup.dataset}'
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
            model.reset_map()
            foundimages = 0
            for i in indices:
                print(f'Image {i}')
                image, groundtruth = setup.preprocess_dataset(i)
                keypoints, visibilities, image, groundtruth = model.preprocess(image, groundtruth, model.inputdimensions)
                if np.average(keypoints) != 0.0:
                    foundimages += 1
                else :
                    print(f'Image {i} not found')
                model.infer_image(image, groundtruth, keypoints, False)
            print(f'{model.modelname}: Found {foundimages} out of {len(indices)} images')
            model.drawGraphs(FILENAME)

    if setup.dataset == 'MOCAP':
        setup.MotionCapture.stop()
