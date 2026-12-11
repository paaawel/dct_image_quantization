import numpy as np

#prosta funkcja - przycina wartości po idct do zakresu [0, 255] i zamienia na liczby całkowite typu uint8
def clip_to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.round(image), 0, 255).astype(np.uint8)