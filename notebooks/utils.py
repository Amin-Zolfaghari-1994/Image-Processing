# Utilizing a function for showing images and their histograms

from typing import List
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import skimage.data as data
import skimage.io as io
from skimage import exposure
from skimage import util


def imshow(images: List, histogram=False, cumulative=False):
    images_num = len(images)

    # Plotting an image with its histogram and cumulative distribution if required
    if images_num == 1:

        # Neither histogram nor cumulative distribution is required
        if not histogram:

            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(6, 4))
            if len(images[0].shape) == 2:
                ax.imshow(images[0], cmap='gray')
            else:
                ax.imshow(images[0])
            ax.axis('off')

        # Only histogram is required
        elif histogram and not cumulative:

            fig, axs = plt.subplots(1, 2, figsize=(10, 4))
            if len(images[0].shape) == 2:
                axs[0].imshow(images[0], cmap='gray')
            else:
                axs[0].imshow(images[0])
            axs[0].axis('off')
            # axs[0].imshow(images[0])

            hist, bin_centers = exposure.histogram(images[0], nbins=256)
            axs[1].plot(bin_centers, hist)

        # Both are required
        elif histogram and cumulative:

            fig, axs = plt.subplots(1, 3, figsize=(14, 4))
            # axs[0].imshow(images[0])
            if len(images[0].shape) == 2:
                axs[0].imshow(images[0], cmap='gray')
            else:
                axs[0].imshow(images[0])
            axs[0].axis('off')

            hist, bin_centers = exposure.histogram(images[0], nbins=256)
            axs[1].plot(bin_centers, hist)

            cdf, bin_centers = exposure.cumulative_distribution(images[0], nbins=256)
            axs[2].plot(bin_centers, cdf)


    # Plotting multiple images with their histograms and cumulative distributions if required
    else:

        # Neither histogram nor cumulative distribution is required
        if not histogram:
            fig, axs = plt.subplots(nrows=images_num, ncols=1, figsize=(6, images_num * 4))
            for i in range(images_num):
                if len(images[i].shape) == 2:
                    axs[i].imshow(images[i], cmap='gray')
                else:
                    axs[i].imshow(images[i])
                axs[i].axis('off')

        # Only histogram is required
        elif histogram and not cumulative:
            fig, axs = plt.subplots(nrows=images_num, ncols=2, figsize=(10, images_num * 4))
            for i in range(images_num):
                if len(images[i].shape) == 2:
                    axs[i, 0].imshow(images[i], cmap='gray')
                else:
                    axs[i, 0].imshow(images[i])
                axs[i, 0].axis('off')

                hist, bin_centers = exposure.histogram(images[i], nbins=256)
                axs[i, 1].plot(bin_centers, hist)

        # Both are required
        elif histogram and cumulative:
            fig, axs = plt.subplots(nrows=images_num, ncols=3, figsize=(14, images_num * 4))
            for i in range(images_num):
                if len(images[i].shape) == 2:
                    axs[i, 0].imshow(images[i], cmap='gray')
                else:
                    axs[i, 0].imshow(images[i])
                axs[i, 0].axis('off')

                hist, bin_centers = exposure.histogram(images[i], nbins=256)
                axs[i, 1].plot(bin_centers, hist)

                cdf, bin_centers = exposure.cumulative_distribution(images[i], nbins=256)
                axs[i, 2].plot(bin_centers, cdf)


def filter(image, kernel, flip=False):
    image = util.img_as_float(image)

    k = kernel.shape[0]
    if flip:
        kernel = np.fliplr(np.flipud(kernel))

    width = k // 2
    padded_image = np.pad(image, pad_width=width, mode='constant', constant_values=0)
    m, n = padded_image.shape

    filtered = np.zeros_like(image)

    for i in range(m - 2 * width):
        for j in range(n - 2 * width):
            value = padded_image[i: i + k, j:j + k] * kernel
            filtered[i, j] = np.sum(np.ravel(value))

    return filtered