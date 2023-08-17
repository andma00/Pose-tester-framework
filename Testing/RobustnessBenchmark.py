import cv2
import numpy as np


class ImageJitter:
    def __init__(self, image_path, intensity):
        self.image = cv2.imread(image_path)
        self.intensity = intensity
        self.var = 50

    def add_gaussian_noise(self):
        row, col, ch = self.image.shape
        sigma = self.var ** 1 / self.intensity
        # mean = 1 / self.intensity
        mean = 0
        gauss = np.random.normal(mean * self.intensity, sigma, (row, col, ch))
        gauss = gauss.reshape(row, col, ch)
        noisy = self.image + gauss
        return np.clip(noisy, 0, 255).astype(np.uint8)

    def add_blur(self, kernel_size=5):
        return cv2.GaussianBlur(self.image, (kernel_size, kernel_size), 0)

    def change_resolution(self):
        scale_factor = 1 / self.intensity
        # Downsample
        small = cv2.resize(self.image, (0, 0), fx=scale_factor, fy=scale_factor)
        # Upsample
        return cv2.resize(small, (self.image.shape[1], self.image.shape[0]))

    def change_resolution_no_upsample(self):
        scale_factor = 1 / self.intensity
        # Downsample
        return cv2.resize(self.image, (0, 0), fx=scale_factor, fy=scale_factor)

    def adjust_brightness(self, factor):
        # Convert to HSV
        hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        hsv = np.array(hsv, dtype=np.float64)
        hsv[:, :, 2] = hsv[:, :, 2] * factor
        hsv[:, :, 2][hsv[:, :, 2] > 255] = 255
        hsv = np.array(hsv, dtype=np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def adjust_contrast(self, factor):
        f = 131 * (factor - 1) + 127
        alpha_c = f / 127
        gamma_c = 127 * (1 - factor)
        return cv2.convertScaleAbs(self.image, alpha=alpha_c, beta=gamma_c)

    def brighter(self):
        return self.adjust_brightness(self.intensity)

    def darker(self):
        return self.adjust_brightness(1 / self.intensity)

    def more_contrast(self):
        return self.adjust_contrast(self.intensity)

    def less_contrast(self):
        return self.adjust_contrast(1 / self.intensity)

    def save_image(self, image, filename):
        cv2.imwrite(filename, image)

    def display_image(self, image, window_name="Image"):
        cv2.imshow(window_name, image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    jitter = ImageJitter("/home/andreas/PycharmProjects/pythonProject2/Old/Frameworks/footage/test_image3.jpg",2)

    # Example usages:
    noisy_img = jitter.add_gaussian_noise()
    blurred_img = jitter.add_blur()
    low_res_img = jitter.change_resolution()
    bright_img = jitter.brighter()
    more_contrast_img = jitter.more_contrast()
    darker_img = jitter.darker()
    less_contrast_img = jitter.less_contrast()

    jitter.display_image(blurred_img, "Blurred Image")
    jitter.display_image(low_res_img, "Low Resolution Image")
    jitter.display_image(noisy_img, "Noisy Image")

    jitter.display_image(bright_img, "Brightened Image")
    jitter.display_image(more_contrast_img, "Contrast Adjusted Image")
    jitter.display_image(darker_img, "Darkened Image")
    jitter.display_image(less_contrast_img, "Contrast Adjusted Image")

