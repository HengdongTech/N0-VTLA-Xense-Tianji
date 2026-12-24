import numpy as np
from PIL import Image


def convert_to_uint8(img: np.ndarray) -> np.ndarray:
    """Converts an image to uint8 if it is a float image.

    This is important for reducing the size of the image when sending it over the network.
    """
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).astype(np.uint8)
    return img


def resize_with_pad(images: np.ndarray, height: int, width: int, method=Image.BILINEAR) -> np.ndarray:
    """Replicates tf.image.resize_with_pad for multiple images using PIL. Resizes a batch of images to a target height.

    Args:
        images: A batch of images in [..., height, width, channel] format.
        height: The target height of the image.
        width: The target width of the image.
        method: The interpolation method to use. Default is bilinear.

    Returns:
        The resized images in [..., height, width, channel].
    """
    # If the images are already the correct size, return them as is.
    if images.shape[-3:-1] == (height, width):
        return images

    original_shape = images.shape

    images = images.reshape(-1, *original_shape[-3:])
    resized = np.stack([_resize_with_pad_pil(Image.fromarray(im), height, width, method=method) for im in images])
    return resized.reshape(*original_shape[:-3], *resized.shape[-3:])


def _resize_with_pad_pil(image: Image.Image, height: int, width: int, method: int) -> Image.Image:
    """Replicates tf.image.resize_with_pad for one image using PIL. Resizes an image to a target height and
    width without distortion by padding with zeros.

    Unlike the jax version, note that PIL uses [width, height, channel] ordering instead of [batch, h, w, c].
    """
    cur_width, cur_height = image.size
    if cur_width == width and cur_height == height:
        return image  # No need to resize if the image is already the correct size.

    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized_image = image.resize((resized_width, resized_height), resample=method)

    zero_image = Image.new(resized_image.mode, (width, height), 0)
    pad_height = max(0, int((height - resized_height) / 2))
    pad_width = max(0, int((width - resized_width) / 2))
    zero_image.paste(resized_image, (pad_width, pad_height))
    assert zero_image.size == (width, height)
    return zero_image


SPARSH_TARGET_HW = (448, 256)
SPARSH_NEUTRAL_BYTE = 127
SPARSH_NEUTRAL = SPARSH_NEUTRAL_BYTE / 255.0


def resize_tactile_full_frame(
    image: np.ndarray, target_hw: tuple[int, int] = SPARSH_TARGET_HW
) -> np.ndarray:
    """Orient an HWC uint8 frame and resize it without discarding or distorting the edges."""
    import cv2

    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Tactile resize requires an HWC uint8 RGB frame")
    h, w = image.shape[:2]
    height, width = target_hw
    if min(h, w, height, width) <= 0 or max(h, w) * width != min(h, w) * height:
        raise ValueError(
            f"Cannot resize {h}x{w} to {height}x{width} without cropping, padding or distortion. "
            "For Sparsh use native 7:4 tactile frames (e.g. 400x700)."
        )
    if h < w:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def preprocess_tactile_full_frame(
    curr: np.ndarray,
    prev: np.ndarray | None,
    bg: np.ndarray,
    *,
    height: int = SPARSH_TARGET_HW[0],
    width: int = SPARSH_TARGET_HW[1],
    allow_missing_prev_fallback: bool = True,
) -> np.ndarray:
    """Native RGB triplet to float32 HWC6, current then history, without cropping."""
    from n0vtla.models_pytorch.sparsh_preprocess import build_sparsh_pair_numpy

    return build_sparsh_pair_numpy(
        curr, prev, bg,
        encoding="uint8_rgb_0_255" if np.asarray(curr).dtype == np.uint8 else "float_rgb_0_1",
        target_hw=(height, width),
        allow_missing_prev_fallback=allow_missing_prev_fallback,
    )
