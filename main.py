import cv2
import numpy as np

from src.preprocessing.preprocessing import (
    load_image_grayscale,
    load_image_ycbcr,
    ycbcr_to_rgb,
    pad_image,
    unpad_image,
    split_into_blocks,
    merge_blocks,
)
from src.transforms.dct import compute_dct, compute_idct
from src.processing.quantization import (
    quantize_block,
    dequantize_block,
    quantize_single_coeff,
    dequantize_single_coeff,
)
from src.postprocessing.postprocess import clip_to_uint8
from src.metrics.quality import calculate_metrics


# ==========================================
# TEST 1: TRYB BLOKOWY (Obraz monochromatyczny)
# ==========================================
IMAGE_PATH = "test.jpg"
N = 8

# Przykładowa macierz kwantyzacji 8x8 (im większa liczba, tym mocniejsza kompresja/zniekształcenia)
Q_matrix = np.full((N, N), 50.0)
Q_matrix[0, 0] = 10.0  # Mniejsza kwantyzacja dla składowej stałej (jasności)

# 1. Preprocessing
orig_gray = load_image_grayscale(IMAGE_PATH)
padded, orig_shape = pad_image(orig_gray, N)
blocks = split_into_blocks(padded, N)

# 2. DCT -> Kwantyzacja -> Dekwantyzacja -> IDCT dla każdego bloku
processed_blocks = []
for block in blocks:
    dct_b = compute_dct(block)
    q_b = quantize_block(dct_b, Q_matrix)
    deq_b = dequantize_block(q_b, Q_matrix)
    rec_b = compute_idct(deq_b)
    processed_blocks.append(rec_b)

processed_blocks = np.array(processed_blocks)

# 3. Składanie i Postprocessing
merged = merge_blocks(processed_blocks, padded.shape)
unpadded = unpad_image(merged, orig_shape)

orig_uint8 = clip_to_uint8(orig_gray)
rec_uint8 = clip_to_uint8(unpadded)

# 4. Wyniki i zapis
wyniki_blok = calculate_metrics(orig_uint8, rec_uint8)
print("WYNIKI TRYB BLOKOWY (8x8):", wyniki_blok)
cv2.imwrite("efekt_blokowy.png", rec_uint8)


# ==========================================
# TEST 2: TRYB PEŁNOOBRAZOWY (Obraz kolorowy)
# ==========================================
orig_ycbcr = load_image_ycbcr(IMAGE_PATH)
orig_rgb_uint8 = clip_to_uint8(ycbcr_to_rgb(orig_ycbcr))

# Kwantyzujemy współczynnik (x=0, y=0) krokiem Q=500 dla każdego z 3 kanałów
rec_channels = []
for c in range(3):
    channel = orig_ycbcr[:, :, c]
    dct_full = compute_dct(channel)
    q_full = quantize_single_coeff(dct_full, x=0, y=0, q_step=50000.0)
    deq_full = dequantize_single_coeff(q_full, x=0, y=0, q_step=50000.0)
    rec_channels.append(compute_idct(deq_full))

rec_ycbcr = np.stack(rec_channels, axis=-1)
rec_rgb_uint8 = clip_to_uint8(ycbcr_to_rgb(rec_ycbcr))

wyniki_pelny = calculate_metrics(orig_rgb_uint8, rec_rgb_uint8)
print("WYNIKI TRYB PEŁNOOBRAZOWY:", wyniki_pelny)
# OpenCV zapisuje w BGR, więc odwracamy kolejność kanałów [:, :, ::-1]
cv2.imwrite("efekt_pelnoobrazowy.png", rec_rgb_uint8[:, :, ::-1])