import numpy as np

COCO_EDGES = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8,10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]

BLAZEPOSE_EDGES = [(0, 1), (0, 4), (1, 2), (2, 3), (3, 7), (4, 5), (5, 6), (6, 8), (9, 10),
                   (11, 12), (12, 14), (14, 16), (16, 22), (16, 18), (16, 22), (18, 20),
                   (12, 24), (24, 26), (26, 28), (28, 32), (28, 30), (30, 32), (24, 23),
                   (11, 13), (13, 15), (15, 21), (15, 17), (15, 19), (19, 17), (11, 23),
                   (23, 25), (25, 27), (27, 29), (27, 31), (29, 31)]

# also valid for posenet
MOVENET_EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 7),
                 (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
                 (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
OPENPOSE_EDGES = {
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11),
    (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17), (2, 16), (5, 17)
}

LSP_EDGES = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (9, 10), (10, 11), (12, 13), (12, 2), (12, 3)]
MOCAP_EDGES = [(0,1),(1,2),(2,3),(3,4),(4,5),(2,6),(6,7),(7,8),(9,10),(10,11),(12,13),(13,14),(3,9),(6,12),(9,12),(3,6)]

MOCAP_DEVIATION = np.array([
    # ---- MOCAP Keypoints
    .26,  # 0 	headtop
    .26,  # 1 	nose
    .26,  # 2 	neck
    .79,  # 3 	Right shoulder
    .72,  # 4 	Right elbow
    .62,  # 5 	Right wrist
    .79,  # 6 	Left shoulder
    .72,  # 7 	Left elbow
    .62,  # 8 	Left wrist
    1.07,  # 9 	Right hip
    .87,  # 10 	Right knee
    .89,  # 11 	Right ankle
    1.07,  # 12 	Left hip
    .87,  # 13 	Left knee
    .89,  # 14 	left ankle
]) / 10.0
COCO_DEVIATION = np.array([
    .26,  # 0 	nose
    .25,  # 1 	left_eye
    .25,  # 2 	right_eye
    .35,  # 3 	left_ear
    .35,  # 4 	right_ear
    .79,  # 5 	left_shoulder
    .79,  # 6 	right_shoulder
    .72,  # 7 	left_elbow
    .72,  # 8 	right_elbow
    .62,  # 9 	left_wrist
    .62,  # 10 	right_wrist
    1.07,  # 11 	left_hip
    1.07,  # 12 	right_hip
    .87,  # 13 	left_knee
    .87,  # 14 	right_knee
    .89,  # 15 	left_ankle
    .89  # 16 	right_ankle
]) #/ 10.0
LSP_DEVIATION = np.array([
    # ---- LSP Keypoints
    .89,  # 1 	Right ankle
    .87,  # 2 	Right knee
    1.07,  # 3 	Right hip
    1.07,  # 4 	Left hip
    .87,  # 5 	Left knee
    .89,  # 6 	left ankle
    .62,  # 7 	Right wrist
    .72,  # 8 	Right elbow
    .79,  # 9 	Right shoulder
    .79,  # 10 	Left shoulder
    .72,  # 11 	Left elbow
    .62,  # 12 	Left wrist
]) / 10.0


# For LSP Neck and Head keypoints are not present that means there are only 12 keypoints master keypoint dictionary
# see blazepose_keypoints.png
# todo reorder this to match the order of the keypoints in the model the order for

#  blazepose is :  0 - nose ,1 - left eye (inner) ,2 - left eye ,3 - left eye (outer) ,4 - right eye (inner) # ,
#  5 - right eye ,6 - right eye (outer) ,7 - left ear ,8 - right ear ,9 - mouth (left) ,10 - mouth (right) ,
#  11 - left shoulder # ,12 - right shoulder ,13 - left elbow ,14 - right elbow ,15 - left wrist ,16 - right wrist ,
#  17 - left pinky ,18 - right pinky # ,19 - left index ,20 - right index ,21 - left thumb ,22 - right thumb ,
#  23 - left hip ,24 - right hip ,25 - left knee # ,26 - right knee ,27 - left ankle ,28 - right ankle ,
#  29 - left heel ,30 - right heel ,31 - left foot index ,32 - right foot index


# COCO also works for :
#       YOLO
#       Detectron2
COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
        "right_ankle"]
LSP = [
    'right_ankle',
    'right_knee',
    'right_hip',
    'left_hip',
    'left_knee',
    'left_ankle',
    'right_wrist',
    'right_elbow',
    'right_shoulder',
    'left_shoulder',
    'left_elbow',
    'left_wrist'
]
MOCAP = [
    'head_top',
    'nose',
    'neck',
    'right_shoulder',
    'right_elbow',
    'right_wrist',
    'left_shoulder',
    'left_elbow',
    'left_wrist',
    'right_hip',
    'right_knee',
    'right_ankle',
    'left_hip',
    'left_knee',
    'left_ankle'
]
# for movenet The order of the 17 keypoint joints is: [nose, left
# eye, right eye, left ear, right ear, left shoulder, right shoulder, left elbow, right elbow, left
# wrist, right wrist, left hip, right hip, left knee, right knee, left ankle, right ankle]
BLAZEPOSE = [
    'nose',
    'left_eye_inner',
    'left_eye',
    'left_eye_outer',
    'right_eye_inner',
    'right_eye',
    'right_eye_outer',
    'left_ear',
    'right_ear',
    'mouth_left',
    'mouth_right',
    'left_shoulder',
    'right_shoulder',
    'left_elbow',
    'right_elbow',
    'left_wrist',
    'right_wrist',
    'left_pinky',
    'right_pinky',
    'left_index',
    'right_index',
    'left_thumb',
    'right_thumb',
    'left_hip',
    'right_hip',
    'left_knee',
    'right_knee',
    'left_ankle',
    'right_ankle',
    'left_heel',
    'right_heel',
    'left_foot_index',
    'right_foot_index'
]
MOVENET = [
    'nose',
    'left_eye',
    'right_eye',
    'left_ear',
    'right_ear',
    'left_shoulder',
    'right_shoulder',
    'left_elbow',
    'right_elbow',
    'left_wrist',
    'right_wrist',
    'left_hip',
    'right_hip',
    'left_knee',
    'right_knee',
    'left_ankle',
    'right_ankle'
]
# posenet keypoints : # 0 	nose# 1 	leftEye# 2 	rightEye# 3 	leftEar# 4 	rightEar# 5 	leftShoulder# 6
# rightShoulder# 7 	leftElbow# 8 	rightElbow# 9 	leftWrist# 10 	rightWrist# 11 	leftHip# 12 	rightHip# 13
# leftKnee# 14 	rightKnee# 15 	leftAnkle# 16 	rightAnkle
POSENET = [
    'nose',
    'left_eye',
    'right_eye',
    'left_ear',
    'right_ear',
    'left_shoulder',
    'right_shoulder',
    'left_elbow',
    'right_elbow',
    'left_wrist',
    'right_wrist',
    'left_hip',
    'right_hip',
    'left_knee',
    'right_knee',
    'left_ankle',
    'right_ankle'
]
# open pose   : #     Nose = 0 #     Neck = 1 #     RShoulder = 2 #     RElbow = 3 #     RWrist = 4 #     LShoulder =
# 5 #     LElbow = 6 #     LWrist = 7 #     RHip = 8 #     RKnee = 9 #     RAnkle = 10 #     LHip = 11 #     LKnee =
# 12 #     LAnkle = 13 #     REye = 14 #     LEye = 15 #     REar = 16 #     LEar = 17 #     Background = 18

OPENPOSE = [
    'nose',
    'neck',
    'right_shoulder',
    'right_elbow',
    'right_wrist',
    'left_shoulder',
    'left_elbow',
    'left_wrist',
    'right_hip',
    'right_knee',
    'right_ankle',
    'left_hip',
    'left_knee',
    'left_ankle',
    'right_eye',
    'left_eye',
    'right_ear',
    'left_ear',
    'background'
]
