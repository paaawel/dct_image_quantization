import numpy as np

#macierz kwantyzacji Q o wymiarach N x N dla tryb BLOKOWY
def quantize_block(dct_block: np.ndarray, q_matrix: np.ndarray) -> np.ndarray:
    return np.round(dct_block / q_matrix)

def dequantize_block(quant_block: np.ndarray, q_matrix: np.ndarray) -> np.ndarray:
    return quant_block * q_matrix

#Dla tryb PELNOOBRAZOWY
def quantize_single_coeff(dct_full: np.ndarray, x: int, y: int, q_step: float) -> np.ndarray:
    result = dct_full.copy()
    result[y, x] = np.round(result[y, x] / q_step)
    return result


def dequantize_single_coeff(quant_full: np.ndarray, x: int, y: int, q_step: float) -> np.ndarray:
    result = quant_full.copy()
    result[y, x] = result[y, x] * q_step
    return result