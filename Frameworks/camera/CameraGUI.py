import tkinter as tk
import threading

import cv2


class GUI(threading.Thread):
    def __init__(self, camera):
        threading.Thread.__init__(self)
        self.camera = camera
        self.autoExpOff = 1
        self.autoExpOn = 3
        self.frameHeight = 480
        self.LRatio = 4 / 3
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.frameHeight * self.LRatio)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frameHeight)
        print(f'CameraGUID: {self.camera.get(cv2.CAP_PROP_GUID)}')
        print(f'CameraBackend: {self.camera.get(cv2.CAP_PROP_BACKEND)}')

    def run(self):
        self.root = tk.Tk()

        self.bAutoExposure = tk.DoubleVar()
        self.bWhiteBalance = tk.DoubleVar()
        self.exposure = tk.Scale(self.root,
                                 label='exposure',
                                 from_=0,
                                 to=5000,
                                 orient="horizontal",
                                 command=self.adjust_exposure,
                                 showvalue=True,
                                 length=300,
                                 )

        self.sharpness = tk.Scale(self.root,
                                  label='sharpness',
                                  from_=0,
                                  to=10,
                                  orient="horizontal",
                                  command=self.adjust_sharpness,
                                  showvalue=True,
                                  length=300,
                                  )

        self.iso = tk.Scale(self.root,
                            label='iso speed',
                            from_=0,
                            to=1000,
                            orient="horizontal",
                            command=self.adjust_iso_speed,
                            showvalue=True,
                            length=300,
                            )
        self.autoexposure = tk.Checkbutton(self.root,
                                           text='Auto Exposure ?',
                                           variable=self.bAutoExposure,
                                           onvalue=self.autoExpOn,
                                           offvalue=self.autoExpOff,
                                           command=self.set_autoExposure
                                           )
        self.autoexpSlider = tk.Scale(self.root,
                                      label='autoexp slider',
                                      from_=-10.0,
                                      to=10.0,
                                      orient="horizontal",
                                      command=lambda value: self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, float(value)),
                                      showvalue=True,
                                      length=300,
                                      resolution=0.01
                                      )

        self.brightness = tk.Scale(self.root,
                                   label='brightness',
                                   from_=-255,
                                   to=255,
                                   orient="horizontal",
                                   command=self.adjust_brightness,
                                   showvalue=True,
                                   length=300
                                   )
        self.contrast = tk.Scale(self.root,
                                 label='contrast',
                                 from_=-100,
                                 to=100,
                                 orient="horizontal",
                                 command=self.adjust_contrast,
                                 showvalue=True,
                                 length=300
                                 )
        self.saturation = tk.Scale(self.root,
                                   label='saturation',
                                   from_=0,
                                   to=100,
                                   orient="horizontal",
                                   command=self.adjust_saturation,
                                   showvalue=True,
                                   length=300
                                   )
        self.framerate = tk.Scale(self.root,
                                  label='framerate',
                                  from_=1,
                                  to=60,
                                  orient="horizontal",
                                  command=self.adjust_framerate,
                                  showvalue=True,
                                  length=300
                                  )
        self.hue = tk.Scale(self.root,
                            label='hue',
                            from_=0,
                            to=360,
                            orient="horizontal",
                            command=self.adjust_hue,
                            showvalue=True,
                            length=300
                            )
        self.gain = tk.Scale(self.root,
                             label='gain',
                             from_=1,
                             to=100,
                             orient="horizontal",
                             command=self.adjust_gain,
                             showvalue=True,
                             length=300
                             )
        self.gamma = tk.Scale(self.root,
                              label='gamma',
                              from_=0,
                              to=255,
                              orient="horizontal",
                              command=self.adjust_gamma,
                              showvalue=True,
                              length=300,
                              )
        self.temperature = tk.Scale(self.root,
                                    label='temperature',
                                    from_=0,
                                    to=10000,
                                    orient="horizontal",
                                    command=self.adjust_temperature,
                                    showvalue=True,
                                    length=300,
                                    )
        self.backlight = tk.Scale(self.root,
                                  label='backlight',
                                  from_=-5,
                                  to=5,
                                  orient="horizontal",
                                  command=self.adjust_backlight,
                                  showvalue=True,
                                  length=300,
                                  )

        self.zoom = tk.Scale(self.root,
                             label='zoom',
                             from_=-1024,
                             to=1024,
                             orient="horizontal",
                             command=lambda value: self.camera.set(cv2.CAP_PROP_ZOOM, float(value)),
                             showvalue=True,
                             length=300,
                             )
        self.autofocus = tk.Scale(self.root,
                                  label='autofocus',
                                  from_=-5,
                                  to=5,
                                  orient="horizontal",
                                  command=lambda value: self.camera.set(cv2.CAP_PROP_AUTOFOCUS, float(value)),
                                  showvalue=True,
                                  length=300,
                                  )
        self.whiteBalance = tk.Checkbutton(self.root,
                                           text='White Balance ? ',
                                           variable=self.bWhiteBalance,
                                           onvalue=1,
                                           offvalue=0,
                                           command=lambda: self.camera.set(cv2.CAP_PROP_AUTO_WB,
                                                                           float(self.bWhiteBalance.get())),
                                           )
        self.wbTemp = tk.Scale(self.root,
                                  label='White Balance Temperature',
                                  from_=0,
                                  to=10000,
                                  orient="horizontal",
                                  command=lambda value: self.camera.set(cv2.CAP_PROP_WB_TEMPERATURE, float(value)),
                                  showvalue=True,
                                  length=300,
                                  )
        self.sharpness.set(5)
        self.sharpness.pack()
        self.iso.set(5)
        self.iso.pack()
        self.autoexposure.pack()
        self.exposure.set(100)
        self.exposure.pack()

        self.brightness.set(100)
        self.brightness.pack()
        self.contrast.set(50)
        self.contrast.pack()
        self.saturation.set(75)
        self.saturation.pack()

        self.framerate.set(30)
        self.framerate.pack()
        self.hue.set(0)
        self.hue.pack()
        self.gain.set(0)
        self.gain.pack()
        self.gamma.set(0)
        self.gamma.pack()

        self.temperature.set(0)
        self.temperature.pack()
        self.backlight.set(0)
        self.backlight.pack()
        self.zoom.set(0)
        self.zoom.pack()
        self.autofocus.set(0)
        self.autofocus.pack()
        self.whiteBalance.pack()
        self.wbTemp.set(0)
        self.wbTemp.pack()
        # debug
        # self.autoexpSlider.set(0.0)
        # self.autoexpSlider.pack()

        self.root.mainloop()

    def set_autoExposure(self):
        print(f"New slider value: {self.bAutoExposure.get()}")

        self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, float(self.bAutoExposure.get()))

    def adjust_backlight(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_BACKLIGHT, float(value))

    def adjust_temperature(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_TEMPERATURE, float(value))

    def adjust_gamma(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_GAMMA, float(value))

    def adjust_hue(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_HUE, float(value))

    def adjust_gain(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_GAIN, float(value))

    def adjust_framerate(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_FPS, float(value))

    def adjust_brightness(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_BRIGHTNESS, float(value))

    def adjust_contrast(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_CONTRAST, float(value))

    def adjust_saturation(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_SATURATION, float(value))

    def adjust_exposure(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_EXPOSURE, float(value))

    def adjust_sharpness(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_SHARPNESS, float(value))

    def adjust_iso_speed(self, value):
        # print(f"New slider value: {value}")
        self.camera.set(cv2.CAP_PROP_ISO_SPEED, float(value))
