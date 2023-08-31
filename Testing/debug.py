import cv2

SUBJECTS = [
    'AMa',
    'AWalkaddour',
    'CAkildyiz',
    'CMetin',
    'MZens'
]

def get_resolution(video_path):
    intensity = 2
    scale_factor = 1 / (intensity*2)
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
