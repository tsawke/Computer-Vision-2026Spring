import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def my_imfilter(image, filter):
    assert filter.shape[0] % 2 == 1
    assert filter.shape[1] % 2 == 1

    image = np.asarray(image)
    filter = np.asarray(filter)

    if image.ndim not in (2, 3):
        raise ValueError("image must be 2D or 3D")
    if filter.ndim != 2:
        raise ValueError("filter must be 2D")

    pad_h = filter.shape[0] // 2
    pad_w = filter.shape[1] // 2

    if image.ndim == 2:
        padded = np.pad(
            image,
            ((pad_h, pad_h), (pad_w, pad_w)),
            mode="constant",
            constant_values=0,
        )
        windows = sliding_window_view(padded, filter.shape)
        filtered_image = np.tensordot(windows, filter, axes=((2, 3), (0, 1)))
    else:
        padded = np.pad(
            image,
            ((pad_h, pad_h), (pad_w, pad_w), (0, 0)),
            mode="constant",
            constant_values=0,
        )
        windows = sliding_window_view(padded, filter.shape, axis=(0, 1))
        filtered_image = np.tensordot(windows, filter, axes=((3, 4), (0, 1)))

    return filtered_image.astype(image.dtype, copy=False)


def create_hybrid_image(image1, image2, filter):
    assert image1.shape[0] == image2.shape[0]
    assert image1.shape[1] == image2.shape[1]
    assert image1.shape[2] == image2.shape[2]

    image1 = np.asarray(image1)
    image2 = np.asarray(image2)

    low_frequencies = my_imfilter(image1, filter)
    high_frequencies = image2 - my_imfilter(image2, filter)
    hybrid_image = np.clip(low_frequencies + high_frequencies, 0.0, 1.0)

    return low_frequencies, high_frequencies, hybrid_image
