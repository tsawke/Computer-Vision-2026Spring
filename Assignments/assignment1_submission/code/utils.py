from pathlib import Path

import numpy as np
from PIL import Image


if hasattr(Image, 'Resampling'):
  _BICUBIC = Image.Resampling.BICUBIC
else:
  _BICUBIC = Image.BICUBIC


def _code_dir():
  return Path(__file__).resolve().parent


def _legacy_data_candidate(path):
  path = Path(path)
  parts = list(path.parts)
  if 'data' in parts:
    suffix = Path(*parts[parts.index('data') + 1:])
  else:
    suffix = Path(path.name)
  return _code_dir().parents[1] / 'Assignment-1' / 'data' / suffix


def resolve_path(path):
  path = Path(path)
  candidates = [
      path,
      Path.cwd() / path,
      _code_dir() / path,
      _code_dir().parent / path,
      _legacy_data_candidate(path),
  ]
  for candidate in candidates:
    if candidate.exists():
      return candidate
  return candidates[0]


def gaussian_vector(size, sigma):
  radius = size // 2
  x = np.arange(-radius, radius + 1, dtype=np.float32)
  kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
  kernel /= np.sum(kernel)
  return kernel.reshape(-1, 1)


def gaussian_kernel(cutoff_frequency, truncate=4):
  size = int(cutoff_frequency * truncate + 1)
  if size % 2 == 0:
    size += 1
  vector = gaussian_vector(size, cutoff_frequency)
  return vector @ vector.T


def resize_image(image, scale_factor=None, size=None):
  if scale_factor is None and size is None:
    raise ValueError('either scale_factor or size must be provided')

  pil_image = Image.fromarray(single2im(image.copy()))
  if size is None:
    width = max(1, int(round(pil_image.width * scale_factor)))
    height = max(1, int(round(pil_image.height * scale_factor)))
    size = (width, height)
  resized = pil_image.resize(size, resample=_BICUBIC)
  return im2single(np.asarray(resized))


def vis_hybrid_image(hybrid_image):
  scales = 5
  scale_factor = 0.5
  padding = 5
  original_height = hybrid_image.shape[0]
  num_colors = 1 if hybrid_image.ndim == 2 else 3

  output = np.copy(hybrid_image)
  cur_image = np.copy(hybrid_image)
  for _ in range(2, scales + 1):
    output = np.hstack((
        output,
        np.ones((original_height, padding, num_colors), dtype=np.float32),
    ))

    cur_image = resize_image(cur_image, scale_factor=scale_factor)

    pad = np.ones(
        (original_height - cur_image.shape[0], cur_image.shape[1], num_colors),
        dtype=np.float32,
    )
    tmp = np.vstack((pad, cur_image))
    output = np.hstack((output, tmp))

  return output


def im2single(im):
  return np.asarray(im).astype(np.float32) / 255.0


def single2im(im):
  im = np.clip(np.asarray(im), 0.0, 1.0)
  return (im * 255.0).round().astype(np.uint8)


def load_image(path):
  image = Image.open(resolve_path(path)).convert('RGB')
  return im2single(np.asarray(image))


def save_image(path, im):
  output_path = Path(path)
  if not output_path.is_absolute():
    output_path = (Path.cwd() / output_path).resolve()
  output_path.parent.mkdir(parents=True, exist_ok=True)
  image = Image.fromarray(single2im(im.copy()))
  image_format = output_path.suffix.lstrip('.').upper()
  if image_format == 'JPG':
    image_format = 'JPEG'
  with output_path.open('wb') as handle:
    image.save(handle, format=image_format)
  return True


def im_range(im):
  im = np.asarray(im).astype(np.float32)
  im -= im.min()
  max_value = im.max()
  if max_value == 0:
    return np.zeros_like(im)
  return im / max_value
