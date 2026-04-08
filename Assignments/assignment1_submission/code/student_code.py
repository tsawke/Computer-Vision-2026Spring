import numpy as np


def _normalize_image(image):
    image = np.asarray(image)
    if image.ndim == 2:
        return image[:, :, None], True
    if image.ndim == 3:
        return image, False
    raise ValueError("image must be either grayscale or RGB")


def my_imfilter(image, filter):
    """
    Apply a 2D correlation filter to an image and return the filtered image.

    Args
    - image: numpy nd-array of dim (m, n) or (m, n, c)
    - filter: numpy nd-array of dim (k, l)
    Returns
    - filtered_image: numpy nd-array with the same spatial size as image
    """

    assert filter.shape[0] % 2 == 1
    assert filter.shape[1] % 2 == 1

    image, squeeze_channel = _normalize_image(image)
    filter = np.asarray(filter)

    if filter.ndim != 2:
        raise ValueError("filter must be 2D")

    pad_h = filter.shape[0] // 2
    pad_w = filter.shape[1] // 2
    accum_dtype = np.result_type(image.dtype, filter.dtype, np.float32)

    padded = np.pad(
        image.astype(accum_dtype, copy=False),
        ((pad_h, pad_h), (pad_w, pad_w), (0, 0)),
        mode="constant",
        constant_values=0,
    )

    filtered_image = np.zeros(image.shape, dtype=accum_dtype)
    image_height, image_width = image.shape[:2]

    for row in range(filter.shape[0]):
        row_slice = slice(row, row + image_height)
        for col in range(filter.shape[1]):
            weight = filter[row, col]
            if weight == 0:
                continue
            col_slice = slice(col, col + image_width)
            filtered_image += weight * padded[row_slice, col_slice, :]

    if squeeze_channel:
        filtered_image = filtered_image[:, :, 0]

    if np.issubdtype(np.asarray(image).dtype, np.floating):
        return filtered_image.astype(np.asarray(image).dtype, copy=False)
    return filtered_image


def create_hybrid_image(image1, image2, filter):
    """
    Takes two images and creates a hybrid image. Returns the low
    frequency content of image1, the high frequency content of
    image2, and the hybrid image.
    """

    assert image1.shape[0] == image2.shape[0]
    assert image1.shape[1] == image2.shape[1]
    assert image1.shape[2] == image2.shape[2]

    image1 = np.asarray(image1)
    image2 = np.asarray(image2)

    low_frequencies = my_imfilter(image1, filter)
    high_frequencies = image2 - my_imfilter(image2, filter)
    hybrid_image = np.clip(low_frequencies + high_frequencies, 0.0, 1.0)

    return low_frequencies, high_frequencies, hybrid_image
