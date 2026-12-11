import numpy as np
import cv2


#Wczytuje obraz z dysku za pomocą OpenCV i konwersja do YCBCR
#Dostaje filepathczyli sciezke do pliku graficznego
#Zwraca macierz 3D typu float64 o wymiarach (H, W, 3) z kanałami [Y, Cb, Cr] w zakresie [0, 255]

def load_image_ycbcr(filepath: str)->np.array:
    data = np.fromfile(filepath, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Nie udalo sie wczytac obrazu: {filepath}. Zwroc uwage czy sciezka nie ma polskich znakow")
    ycrcb = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2YCrCb) * 255.0

    ycbcr = ycrcb[:, :, [0, 2, 1]].astype(np.float64)
    return ycbcr


#Wczytuje obraz z dysku za pomocą OpenCV w trybie monochromatycznym
#Dostaje filepathczyli sciezke do pliku graficznego
#Zwraca macierz 2D typu float64 o wymiarach HxW z wartościami luminancji w zakresie [0, 255]

def load_image_grayscale(filepath: str)->np.array:
    data = np.fromfile(filepath, dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
            raise ValueError(f"Nie udalo sie wczytac obrazu: {filepath}. Zwroc uwage czy sciezka nie ma polskich znakow")

    return gray.astype(np.float64)


#Konwersja obrazu 3D z przestrzeni YCbCr z powrotem do RGB.
def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:

    if ycbcr.ndim != 3 or ycbcr.shape[2] != 3:
        raise ValueError("Oczekiwano macierzy 3D o wymiarach (H, W, 3).")

    # Przywrócenie kolejności kanałów wymaganej przez OpenCV (YCbCr -> YCrCb)
    ycrcb = ycbcr[:, :, [0, 2, 1]]

    # Konwersja odwrotna w float32 ze skalowaniem [0, 1] dla zachowania precyzji
    rgb = cv2.cvtColor((ycrcb / 255.0).astype(np.float32), cv2.COLOR_YCrCb2RGB) * 255.0

    return rgb.astype(np.float64)


#Dopełnia obraz (2D lub 3D) od dołu i prawej strony do wielokrotności block_size
#Dostaje image: macierz obrazu 2D (H, W) lub 3D (H, W, 3) i block_size: rozmiar bloku N
#Zwraca krotke czyli dopelniona macierz i zachowuje orginalne wymiary H x W
def pad_image(image: np.ndarray, block_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    if block_size <= 0:
        raise ValueError("Rozmiar bloku N musi byc liczba > 0")

    H, W = image.shape[:2]
    pad_h = (block_size - (H % block_size)) % block_size
    pad_w = (block_size - (W % block_size)) % block_size

    if pad_h == 0 and pad_w == 0:
        return image, (H, W)
    
    padded = cv2.copyMakeBorder(
        image,
        top=0,
        bottom=pad_h,
        left=0,
        right=pad_w,
        borderType=cv2.BORDER_REPLICATE
    )
    return padded, (H, W)

#Operacja przeciwna do powyższej czyli "odpełnianie" obrazka
def unpad_image(image: np.ndarray, original_shape: tuple[int, int]) -> np.ndarray:

    H, W = original_shape
    if image.shape[0] < H or image.shape[1] < W:
        raise ValueError(f"Wymiary obrazu {image.shape[:2]} są mniejsze niż docelowe {(H, W)}.")
    return image[:H, :W]


#Operacje na blokach - operacje cięcia macierzy na wybrany blok przez użytkownika N x N 
# dostaje macierz 2D o wymiarach H_pad x W_pad podzielnych przez block_size czyli rozmiar bloku N
# Zwraca tablicę 3D o wymiarach liczba_bloków, N, N) ułożoną wierszami od lewej do prawej, z góry na dół
  

def split_into_blocks(channel: np.ndarray, block_size: int) -> np.ndarray:
    if channel.ndim != 2:
        raise ValueError("Funkcja przyjmuje macierz 2D (dla YCbCr podawaj kanały osobno).")

    H, W = channel.shape
    if H % block_size != 0 or W % block_size != 0:
        raise ValueError(f"Wymiary obrazu ({H}x{W}) nie dzielą się przez N={block_size}.")

    blocks = []
    for y in range(0, H, block_size):
        for x in range(0, W, block_size):
            block = channel[y : y + block_size, x : x + block_size]
            blocks.append(block)

    return np.array(blocks, dtype=channel.dtype)


#Operacja przeciwna do powyższej czyli składanie bloków spowrotem w całość
def merge_blocks(blocks: np.ndarray, padded_shape: tuple[int, int]) -> np.ndarray:
    if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2]:
        raise ValueError("Oczekiwano tablicy bloków kwadratowych o wymiarach (liczba_bloków, N, N).")

    H, W = padded_shape
    block_size = blocks.shape[1]
    expected_blocks = (H // block_size) * (W // block_size)

    if H % block_size != 0 or W % block_size != 0 or blocks.shape[0] != expected_blocks:
        raise ValueError(f"Liczba bloków ({blocks.shape[0]}) nie pasuje do wymiarów {H}x{W} dla N={block_size}.")

    channel = np.zeros((H, W), dtype=blocks.dtype)
    idx = 0
    for y in range(0, H, block_size):
        for x in range(0, W, block_size):
            channel[y : y + block_size, x : x + block_size] = blocks[idx]
            idx += 1

    return channel