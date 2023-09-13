import os
import random

import cv2
import numpy as np
import pandas as pd

from setup_models import Setup
from RobustnessBenchmark import ImageJitter

INTENSITIES = {
    "high": 3,
    "low": 1.5
}
TESTS = [
    'baseline',
    'blur',
    'brighter',
    'darker',
    'gaussian_noise',
    'less_contrast',
    'more_contrast',
    'downsample',
    'occlussion'
]
DATASETS = [
    #'MOCAP',
    'INTENSE',
    'LSP'
]
for dataset in DATASETS:

    setup = Setup(dataset,50,5)
    setup.setup_models()

    if setup.dataset == 'LSP':
        TESTS.remove('downsample')

    for IntensityLabel, Intensity in INTENSITIES.items():
        columns = []
        rows = []
        for test in TESTS:
            robustnessBenchmark = ImageJitter(Intensity, test)
            for model in setup.models:
                model.reset_map()
                for i in setup.indices:
                    print(f'I : {i} S : {0} M : {model.modelname} T : {test} I : {IntensityLabel}')
                    image, groundtruth = setup.preprocess_dataset(i)
                    if not test == 'baseline':
                        image = robustnessBenchmark.run(image)
                    keypoints, visibilities, image, groundtruth = model.preprocess(image, groundtruth,
                                                                                   model.inputdimensions)
                    cv2.imshow('Image', image)
                    cv2.waitKey()
                    model.infer_image(image, groundtruth, keypoints, False)
                model.drawGraphs(f'{setup.dataset}_robustness_{test}_{IntensityLabel}')
                columns.append(model.getMeanAveragePrecision())
            rows.append(columns)
            columns = []
        print(f'Intensity : {IntensityLabel} , Data : {setup.dataset}')
        rows = np.array(rows)
        print(rows)
        df = pd.DataFrame(rows, columns=[model.modelname for model in setup.models], index=TESTS)
        df.to_csv(f'{setup.dataset}_{IntensityLabel}_robustness.csv')

    if setup.dataset == 'MOCAP' or setup.dataset == 'INTENSE':
        setup.MotionCapture.stop()

#os.system("sudo systemctl suspend")

