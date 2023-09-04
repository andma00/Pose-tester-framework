import os
import random

import cv2
import numpy as np
import pandas as pd


from setup_models import Setup
setup = Setup('MOCAP')
setup.setup_models()


from RobustnessBenchmark import ImageJitter

INTENSITIES = {
    "low": 1.5,
    # "medium" : 1.75,
    "high": 3
}
TESTS = [
     #'baseline'
    'gaussian_noise',
    'blur',
    # lsp already low res
    'downsample',
    # 'downsample_no_upsample'.
    'brighter',
    'darker',
    'more_contrast',
    'less_contrast',
]

indices = []
if setup.dataset == 'LSP':
    sample_amount = 50
    indices = random.sample(range(0, 999), sample_amount)
elif setup.dataset == 'MOCAP':
    framestep = 5
    indices = range(0,setup.MotionCapture.maxFrames-1, framestep)

# debug
#indices = [0]

for IntensityLabel, Intensity in INTENSITIES.items():
    columns = []
    rows = []
    for test in TESTS:
        robustnessBenchmark = ImageJitter(Intensity, test)
        for model in setup.models:
            for i in indices:
                print(f'I : {i} S : {0} M : {model.modelname} T : {test} I : {IntensityLabel}')
                image, groundtruth = setup.preprocess_dataset(i)
                if not test == 'baseline':
                    image = robustnessBenchmark.run(image)
                keypoints, visibilities, image, groundtruth = model.preprocess(image, groundtruth,
                                                                               model.inputdimensions)
                model.infer_image(image, groundtruth, keypoints, True)
            #model.drawGraphs(f'{setup.dataset}_robustness_{test}_{IntensityLabel}')
            columns.append(model.getMeanAveragePrecision())
        rows.append(columns)
        columns = []
    print(f'Intensity : {IntensityLabel} , Data : {setup.dataset}')
    rows = np.array(rows)
    print(rows)
    df = pd.DataFrame(rows, columns=[model.modelname for model in setup.models], index=TESTS)
    #df.to_csv(f'{setup.dataset}_{IntensityLabel}_robustness.csv')

if setup.dataset == 'MOCAP':
    setup.MotionCapture.stop()

#os.system("sudo systemctl suspend")

