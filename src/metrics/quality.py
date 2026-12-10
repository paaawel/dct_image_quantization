import numpy as np
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

#fajne proste funkcyjki do MSE, PSNR, SSIM, dzialaja dla obrazow 2d i 3d w sensie szare i rgb
def calculate_metrics(original: np.ndarray, reconstructed: np.ndarray) -> dict[str, float]:
    channel_axis = -1 if original.ndim == 3 else None

    mse = mean_squared_error(original, reconstructed)
    psnr = peak_signal_noise_ratio(original, reconstructed, data_range=255)
    ssim = structural_similarity(original, reconstructed, data_range=255, channel_axis=channel_axis)

    return {
        "MSE": float(mse),
        "PSNR": float(psnr),
        "SSIM": float(ssim),
    }