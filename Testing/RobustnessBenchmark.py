import math

import cv2
import numpy as np
path = '/home/andreas/PycharmProjects/pythonProject2/Testing/OverlayImages'
overlay_images = [
    f'{path}/Table.png',
    f'{path}/Plant.png',
    f'{path}/Lamp.png'
]
from PIL import Image

class ImageJitter:


    def __init__(self, intensity,test):
        self.intensity = intensity
        self.overlays = []
        for overlay in overlay_images:
            #image = cv2.imread(overlay, cv2.IMREAD_UNCHANGED)
            #image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
            #image = Image.fromarray(image,)
            image = Image.open(overlay)
            self.overlays.append(image)
        print(f'Intensity: {self.intensity}')
        self.var = 20
        match test:
            case 'baseline':
                self.test = lambda: self.image
            case 'gaussian_noise':
                self.test = self.add_gaussian_noise
            case 'blur':
                self.test = self.add_blur
            case 'downsample':
                self.test = self.change_resolution
            case 'downsample_no_upsample':
                self.test = self.change_resolution_no_upsample
            case 'brighter':
                self.test = self.brighter
            case 'darker':
                self.test = self.darker
            case 'more_contrast':
                self.test = self.more_contrast
            case 'less_contrast':
                self.test = self.less_contrast
            case 'occlussion':
                self.test = self.add_occlussion
    def run(self,image):
        self.image = image.copy()
        return self.test()
    def add_gaussian_noise(self):
        row, col, ch = self.image.shape
        sigma = self.var * self.intensity
        # mean = 1 / self.intensity
        mean = 0
        gauss = np.random.normal(mean * self.intensity, sigma, (row, col, ch))
        gauss = gauss.reshape(row, col, ch)
        noisy = self.image + gauss
        return np.clip(noisy, 0, 255).astype(np.uint8)

    def add_blur(self):
        sigma = 2 ** self.intensity
        return cv2.GaussianBlur(self.image, (0,0),sigma,sigma)

    def change_resolution(self):
        scale_factor = 1 / self.intensity
        # Downsample
        small = cv2.resize(self.image, (0, 0), fx=scale_factor, fy=scale_factor)
        print(f'downsampled from {self.image.shape} to {small.shape}')
        # Upsample
        return cv2.resize(small, (self.image.shape[1], self.image.shape[0]))

    def change_resolution_no_upsample(self):
        scale_factor = 1 / self.intensity
        # Downsample
        small = cv2.resize(self.image, (0, 0), fx=scale_factor, fy=scale_factor)
        print(f'downsampled from {self.image.shape} to {small.shape}')
        return small

    def adjust_brightness(self, factor):
        # Convert to HSV
        print(f'adjusting brightness by {factor}')
        hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        hsv = np.array(hsv, dtype=np.float64)
        hsv[:, :, 2] = hsv[:, :, 2] * factor
        hsv[:, :, 2][hsv[:, :, 2] > 255] = 255
        hsv = np.array(hsv, dtype=np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def adjust_contrast(self, factor):
        print(f'adjusting contrast by {factor}')
        f = 131 * (factor - 1) + 127
        alpha_c = f / 127
        gamma_c = 127 * (1 - factor)
        return cv2.convertScaleAbs(self.image, alpha=alpha_c, beta=gamma_c)

    def brighter(self):
        return self.adjust_brightness(self.intensity)

    def darker(self):
        return self.adjust_brightness(1 / self.intensity)

    def more_contrast(self):
        return self.adjust_contrast(1+(self.intensity/10))

    def less_contrast(self):
        return self.adjust_contrast(1 / self.intensity)

    def save_image(self, image, filename):
        cv2.imwrite(filename, image)

    def display_image(self, image, window_name="Image"):
        cv2.imshow(window_name, image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    def add_occlussion(self):
        # Ensure that the input image has an alpha channel (transparency)
        input_image = Image.fromarray(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB))
        for index in range(0,math.floor(self.intensity)):
            overlay_image = self.overlays[index]
            if overlay_image.mode != 'RGBA':
                overlay_image = overlay_image.convert('RGBA')
            input_image.paste(overlay_image, (0, 0), overlay_image)
        input_image = np.asarray(input_image)
        input_image = cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)
        return input_image



