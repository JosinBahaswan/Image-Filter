# Install OpenCV dengan cara "pip install opencv-python" dan
# Install Matplotlib dengan cara "pip install matplotlib" lewat terminal

import cv2
import matplotlib.pyplot as plt

# Membaca gambar
image = cv2.imread('foto.jpg')

# Konversi BGR ke RGB untuk ditampilkan
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 1. Mean Filter
mean_filter = cv2.blur(image_rgb, (5, 5))

# 2. Gaussian Filter
gaussian_filter = cv2.GaussianBlur(image_rgb, (5, 5), 0)

# 3. Median Filter
median_filter = cv2.medianBlur(image_rgb, 5)

# 4. Bilateral Filter
bilateral_filter = cv2.bilateralFilter(image_rgb, 9, 75, 75)

# 5. Histogram Equalization
gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
hist_eq = cv2.equalizeHist(gray)

# 6. CLAHE
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
clahe_result = clahe.apply(gray)

# Menampilkan hasil
plt.figure(figsize=(15, 10))

plt.subplot(2, 4, 1)
plt.imshow(image_rgb)
plt.title('Original')
plt.axis('off')

plt.subplot(2, 4, 2)
plt.imshow(mean_filter)
plt.title('Mean Filter')
plt.axis('off')

plt.subplot(2, 4, 3)
plt.imshow(gaussian_filter)
plt.title('Gaussian Filter')
plt.axis('off')

plt.subplot(2, 4, 4)
plt.imshow(median_filter)
plt.title('Median Filter')
plt.axis('off')

plt.subplot(2, 4, 5)
plt.imshow(bilateral_filter)
plt.title('Bilateral Filter')
plt.axis('off')

plt.subplot(2, 4, 6)
plt.imshow(hist_eq, cmap='gray')
plt.title('Histogram Equalization')
plt.axis('off')

plt.subplot(2, 4, 7)
plt.imshow(clahe_result, cmap='gray')
plt.title('CLAHE')
plt.axis('off')

plt.tight_layout()
plt.show()
