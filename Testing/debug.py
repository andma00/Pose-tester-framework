from time import sleep

import cv2

from Old.Frameworks.camera.Benchmark import HWMonitor
from Testing.RobustnessBenchmark import ImageJitter

SUBJECTS = [
    'AMa',
    'AWalkaddour',
    'CAkildyiz',
    'CMetin',
    'MZens'
]

INTENSITIES = {
    "low": 1.5,
    # "medium" : 1.75,
    "high": 3
}
# TODO run baseline with framestep 10
TESTS = [
     'baseline',
    #'gaussian_noise',
    #'blur',
    ## lsp already low res
    #'downsample',
    ## 'downsample_no_upsample'.
    #'brighter',
    #'darker',
    #'more_contrast',
    #'less_contrast',
]


def get_resolution(video_path):
    intensity = 2
    scale_factor = 1 / (intensity * 3)
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * scale_factor)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * scale_factor)
    cap.release()
    print(f'Resolution: {width}x{height}')
    return width, height


def get_frame_count(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f'Frame count: {frame_count}')
    return frame_count


def baseline_performance(seconds):
    hwmonitor = HWMonitor('Baseline', 2000)
    for i in range(seconds):
        hwmonitor.frameTimes.append(0.0)
        hwmonitor.run()
        print("tick")
        sleep(1)
        print("tock")
    hwmonitor.evaluate("")


if __name__ == '__main__':
    TotalFramesMotionCapture = 0
    TotalFramesIntense = 0
    for Subject in SUBJECTS:
        print(f'Motion Capture {Subject}')
        TotalFramesMotionCapture += get_frame_count(
            f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/{Subject}/video.mp4')
        print(f'Total Frames Motion Capture: {TotalFramesMotionCapture}')
    for Subject in SUBJECTS:
        path = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{Subject}/video.mp4'
        print(f'Intense {Subject}')
        TotalFramesIntense += get_frame_count(
            path)
        print(f'Total Frames Intense: {TotalFramesIntense}')
        print(f'resolution: {get_resolution(path)}')
    cap = cv2.VideoCapture(f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/AMa/video.mp4')
    # only get first frame :
    ret, image = cap.read()
    cap.release()
    #image = cv2.imread('/home/andreas/PycharmProjects/pythonProject2/Old/Frameworks/footage/test_image3.jpg')
    for IntensityLabel, Intensity in INTENSITIES.items():
        for test in TESTS:
            robustnessBenchmark = ImageJitter(Intensity, test)
            edited_image = robustnessBenchmark.run(image)
            cv2.imshow(f"{IntensityLabel, test}", edited_image)
            cv2.waitKey()
            # if cv2.waitKey() & 0xFF == ord('q'):
            #     break
        #cv2.destroyAllWindows()


    # cv2.destroyAllWindows()
    # baseline_performance(60)
