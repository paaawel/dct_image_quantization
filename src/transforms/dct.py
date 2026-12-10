import numpy as np
from scipy.fft import dctn, idctn


#oblicznaie 2D DCT działa bloku NxN + całego kanału HxW
def compute_dct(matrix: np.ndarray) -> np.ndarray:
    return dctn(matrix, norm="ortho")
#liczy odwrotną 2D DCT (IDCT)
def compute_idct(dct_matrix: np.ndarray) -> np.ndarray:
    return idctn(dct_matrix, norm="ortho")