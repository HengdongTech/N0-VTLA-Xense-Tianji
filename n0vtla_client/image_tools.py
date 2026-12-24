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


def resize_tactile_official_43(
    images: np.ndarray, height: int = 320, width: int = 240, method=Image.BILINEAR
) -> np.ndarray:
    """Format tactile images to Sparsh 4:3 portrait geometry (320x240) without black padding.

    Matches ``preprocess_official_43``: if landscape (H < W), rotate 90 deg clockwise;
    center-crop to target aspect ratio (height / width); bilinear resize to (width, height).
    """
    arr = convert_to_uint8(np.asarray(images))
    original_shape = arr.shape
    flat = arr.reshape(-1, *original_shape[-3:])
    out = []
    target_ratio = float(height) / float(width)
    for im in flat:
        h, w = im.shape[0], im.shape[1]
        if h < w:
            im = np.ascontiguousarray(np.rot90(im, k=-1))
            h, w = im.shape[0], im.shape[1]
        if abs((h / w) - target_ratio) > 1e-3:
            if (h / w) > target_ratio:
                h2 = max(1, int(round(w * target_ratio)))
                y0 = max(0, (h - h2) // 2)
                im = im[y0 : y0 + h2, :]
            else:
                w2 = max(1, int(round(h / target_ratio)))
                x0 = max(0, (w - w2) // 2)
                im = im[:, x0 : x0 + w2]
        if im.shape[0] != height or im.shape[1] != width:
            pil = Image.fromarray(im).resize((width, height), resample=method)
            im = np.asarray(pil)
        out.append(im)
    stacked = np.stack(out)
    return stacked.reshape(*original_shape[:-3], *stacked.shape[-3:])


def preprocess_tactile_bgdiff_official_43(
    curr: np.ndarray,
    prev: np.ndarray | None,
    bg: np.ndarray,
    *,
    height: int = 320,
    width: int = 240,
    allow_missing_prev_fallback: bool = True,
) -> np.ndarray:
    """Compute signed bgdiff at RAW resolution BEFORE rotate + center crop + bilinear resize.

    Accepts ``uint8`` [0, 255] or ``float32`` [0, 1] HWC images and returns float32 ``[0, 1]``
    6-channel ``(height, width, 6)`` arrays without intermediate uint8 quantization after diff.
    """
    # Import lazily so the standalone RGB client still works without the model package.
    from n0vtla.models_pytorch.sparsh_preprocess import build_sparsh_pair_numpy

    return build_sparsh_pair_numpy(
        curr, prev, bg,
        encoding="uint8_rgb_0_255" if np.asarray(curr).dtype == np.uint8 else "float_rgb_0_1",
        target_hw=(height, width),
        allow_missing_prev_fallback=allow_missing_prev_fallback,
    )
