import random

import numpy as np

from setup_models import Setup


DATASETS = [
    'MOCAP',
    'INTENSE',
    'LSP',
]
for dataset in DATASETS:
    setup = Setup(dataset)
    setup.setup_models()
    FILENAME = f'{setup.dataset}'


    for subject in setup.SUBJECTS if dataset == 'MOCAP' or dataset == 'INTENSE' else ['']:
        if setup.dataset == 'MOCAP' or setup.dataset == 'INTENSE':
            setup.MotionCapture.load_video(subject)

        for model in setup.models:
            model.reset_map()
            foundimages = 0
            for i in setup.indices:
                print(f'Image {i}')
                image, groundtruth = setup.preprocess_dataset(i)
                keypoints, visibilities, image, groundtruth = model.preprocess(image, groundtruth, model.inputdimensions)
                if np.average(keypoints) != 0.0:
                    foundimages += 1
                else :
                    print(f'Image {i} not found')
                model.infer_image(image, groundtruth, keypoints, False)
            print(f'{model.modelname}: Found {foundimages} out of {len(setup.indices)} images')
            model.drawGraphs(FILENAME)

    if setup.dataset == 'MOCAP' or setup.dataset == 'INTENSE':
        setup.MotionCapture.stop()
