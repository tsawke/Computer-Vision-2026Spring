# CV - Assignment-I - Writeup - Image Filtering and Hybrid Images

**Name: *****

**Student ID: *****

**Date: **2026.04.06

## Implementation Overview

I kept the required function signatures unchanged and implemented `my_imfilter()` as a NumPy-only 2D correlation routine with explicit zero padding. The final version supports both grayscale and RGB images, accepts arbitrary odd-sized filters (including non-square filters and separable 1D kernels), and returns an output with the same spatial resolution as the input. The implementation deliberately avoids library filtering calls and avoids `sliding_window_view` so that the code remains portable across older NumPy environments.

For `create_hybrid_image()`, I followed the starter pipeline directly:

- `low_frequencies = my_imfilter(image1, filter)`
- `high_frequencies = image2 - my_imfilter(image2, filter)`
- `hybrid_image = clip(low_frequencies + high_frequencies, 0, 1)`

I used zero padding throughout because it matches the notebook skeleton cleanly and makes the implementation easy to reason about. I also treated filtering as correlation rather than kernel-flipped convolution so the behavior matches OpenCV's `filter2D` convention used by the course starter code.

## Filtering Tests

The starter filtering notebook saves six sanity-check outputs. They confirm that the implementation handles identity, low-pass, large separable Gaussian, oriented derivative, Laplacian, and blur-subtraction high-pass behavior correctly.

![Filtering overview](filtering_overview.jpg)

I also ran exact comparisons against a slow nested-loop reference implementation.

| Case | Kernel | Max abs. error |
| --- | --- | ---: |
| Grayscale 5x7 kernel | 5x7 | 1.43051e-06 |
| RGB 7x5 kernel | 7x5 | 0 |
| RGB 1x9 Gaussian | 1x9 | 0 |
| RGB 9x1 Gaussian | 9x1 | 0 |

These errors are effectively numerical round-off, which is the behavior I wanted before trusting the hybrid-image pipeline.

## Hybrid Results

For the core hybrid-image results, I selected one workable `cutoff_frequency` for each image pair and used that value to generate the final outputs shown below. I regenerated all five provided pairs and also added two fully self-contained bonus pairs stored under `code/custom_data/`. The custom face pair uses two aligned frontal portraits with different expressions, and the custom vehicle pair uses two aligned side-profile vehicles with shared wheel anchors.

| Pair | Kind | Chosen cutoff | Why this cutoff worked |
| --- | --- | ---: | --- |
| Dog + Cat | provided | 7 | Classic starter pair with strong near/far interpretation. |
| Motorcycle + Bicycle | provided | 7 | Side-profile vehicle pair with compatible silhouettes. |
| Bird + Plane | provided | 6 | Wing shapes align well while local details stay distinct. |
| Fish + Submarine | provided | 8 | Low frequencies preserve the fish body while the submarine edges survive up close. |
| Marilyn + Einstein | provided | 4 | Face pair where the expression swap is strongest at a smaller cutoff. |
| Calm Portrait + Surprised Portrait | custom | 5 | Programmatically drawn aligned human portraits for a self-contained bonus pair. |
| Tram + Sports Car | custom | 6 | Programmatically drawn side-profile vehicles with shared wheel anchors. |

![All hybrid examples](all_hybrid_examples.jpg)

The best-performing pairs share a similar coarse silhouette but differ in fine edges. The bird/plane and motorcycle/bicycle examples are strong because the large-scale geometry is compatible, while the fish/submarine pair benefits from a slightly larger cutoff that keeps the fish body stable at distance. The custom portrait pair works because the overall face geometry is fixed and only the brows, glasses, and mouth change up close. In other words, choosing an appropriate final cutoff for each pair is part of making the required hybrid results work well.

## Bonus: Custom Pairs and Cutoff Tuning

To push beyond the minimum requirements, I explored three extra-credit directions:

1. Two self-contained custom pairs saved in `code/custom_data/` and rendered below.
2. An explicit parameter-tuning analysis: I ran a cutoff sweep from 3 through 10 for every pair and compared how the perceptual switch changed as the cutoff varied.
3. A runtime comparison between the final implementation and a slow exact reference.

![Custom bonus pairs](custom_pairs_overview.jpg)

The figure below shows two representative cutoff sweeps. This comparison process is part of the bonus analysis rather than a required step of the baseline pipeline. Smaller cutoffs preserve more sharp detail from the high-frequency image, while larger cutoffs make the low-frequency interpretation dominate sooner as the image is viewed from farther away. I used these sweeps to justify the final chosen cutoffs summarized in `pair_cutoff_summary.csv`.

![Representative cutoff sweeps](cutoff_sweep_compact.jpg)

## Runtime / Reference Comparison

| Case | Final impl. (s) | Slow ref. (s) | Speedup | Max abs. error |
| --- | ---: | ---: | ---: | ---: |
| RGB 9x9 on 96x96 | 0.0007 | 0.0408 | 58.17x | 0 |
| RGB 13x13 on 128x128 | 0.0024 | 0.1235 | 51.51x | 0 |

![Runtime comparison](filter_runtime_comparison.png)

The final implementation is much faster than the straightforward nested-loop reference while remaining numerically consistent. That speed difference is large enough to keep the notebook interactive even for bigger Gaussian kernels used in the hybrid-image experiments.

## Conclusions

- Strong hybrid pairs need aligned low-frequency structure and distinct high-frequency details.
- Cutoff tuning matters: too small leaves distracting high-frequency clutter, while too large erases the near-view identity.
- A simple NumPy implementation is enough for this assignment if the memory access pattern is kept vectorized over the image and only loops over filter taps.
