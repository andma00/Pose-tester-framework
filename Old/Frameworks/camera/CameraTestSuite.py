import cv2
import tkinter as tk

from CameraGUI import GUI

# cap.set(cv2.CAP_PROP_EXPOSURE, change.new)


# capture from camera at location 0
cap = cv2.VideoCapture(cv2.CAP_V4L2)
# set the width and height, and UNSUCCESSFULLY set the exposure time
#cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
#cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1024)
#cap.set(cv2.CAP_PROP_SETTINGS,1)
#cap.set(cv2.CAP_PROP_EXPOSURE, 1000)

gui = GUI(cap)
gui.start()

while True:
    ret, img = cap.read()
    cv2.imshow("input", img)
    # cv2.imshow("thresholded", imgray*thresh2)

    key = cv2.waitKey(10)
    if key == 27:
        break

cv2.destroyAllWindows()
cap.release()
