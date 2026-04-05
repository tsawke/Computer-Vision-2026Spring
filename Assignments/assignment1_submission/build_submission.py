import shutil
import subprocess
import sys
import zipfile
import re
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT_DIR = Path(__file__).resolve().parent
CODE_DIR = ROOT_DIR / 'code'
RESULTS_DIR = ROOT_DIR / 'results'
PANDOC_PATH = Path(r'C:\ProgramData\anaconda3\Library\bin\pandoc.exe')
CHROME_CANDIDATES = [
    Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe'),
    Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'),
]
FONT_CANDIDATES = [
    Path(r'C:\Windows\Fonts\segoeui.ttf'),
    Path(r'C:\Windows\Fonts\arial.ttf'),
]
MONO_FONT_CANDIDATES = [
    Path(r'C:\Windows\Fonts\consola.ttf'),
    Path(r'C:\Windows\Fonts\cour.ttf'),
]


def _chrome_path():
  for candidate in CHROME_CANDIDATES:
    if candidate.exists():
      return candidate
  raise FileNotFoundError('Could not find a Chrome/Edge executable for PDF export.')


def _run(command, cwd):
  subprocess.run(command, cwd=cwd, check=True)


def _assets_ready():
  required_outputs = [
      RESULTS_DIR / 'all_hybrid_examples.jpg',
      RESULTS_DIR / 'custom_pairs_overview.jpg',
      RESULTS_DIR / 'filter_runtime_comparison.png',
      RESULTS_DIR / 'writeup.md',
      CODE_DIR / 'custom_data' / 'portrait_calm.png',
      CODE_DIR / 'custom_data' / 'portrait_surprised.png',
      CODE_DIR / 'custom_data' / 'tram_profile.png',
      CODE_DIR / 'custom_data' / 'sports_car_profile.png',
  ]
  return all(path.exists() for path in required_outputs)


def build_assets(force=False):
  if _assets_ready() and not force:
    return

  command = [
      sys.executable,
      '-c',
      (
          "import sys; "
          f"sys.path.insert(0, r'{CODE_DIR}'); "
          "from generate_results import build_all; "
          "build_all()"
      ),
  ]
  _run(command, cwd=ROOT_DIR.parent)


def build_html():
  css_path = RESULTS_DIR / 'report_style.css'
  html_path = RESULTS_DIR / 'writeup.html'
  _run(
      [
          str(PANDOC_PATH),
          str(RESULTS_DIR / 'writeup.md'),
          '--standalone',
          '--from=markdown',
          '--to=html5',
          '--metadata=title:Assignment 1 Writeup',
          f'--css={css_path.name}',
          '--output',
          str(html_path),
      ],
      cwd=RESULTS_DIR,
  )


def build_pdf():
  chrome = _chrome_path()
  html_path = (RESULTS_DIR / 'writeup.html').resolve()
  pdf_path = (RESULTS_DIR / 'writeup.pdf').resolve()
  html_uri = html_path.as_uri()
  command = (
      f"& '{chrome}' --headless=new --disable-gpu --allow-file-access-from-files "
      f"--no-pdf-header-footer --print-to-pdf='{pdf_path}' '{html_uri}'"
  )
  try:
    _run(['powershell', '-NoProfile', '-Command', command], cwd=RESULTS_DIR)
  except subprocess.CalledProcessError:
    pass

  if not pdf_path.exists() or pdf_path.stat().st_size == 0:
    _render_markdown_pdf(RESULTS_DIR / 'writeup.md', pdf_path)


def _load_font(candidates, size):
  for candidate in candidates:
    if candidate.exists():
      return ImageFont.truetype(str(candidate), size)
  return ImageFont.load_default()


def _markdown_elements(markdown_text):
  elements = []
  paragraph_lines = []
  table_lines = []

  def flush_paragraph():
    nonlocal paragraph_lines
    if paragraph_lines:
      elements.append(('paragraph', ' '.join(paragraph_lines)))
      paragraph_lines = []

  def flush_table():
    nonlocal table_lines
    if table_lines:
      elements.append(('table', table_lines))
      table_lines = []

  for raw_line in markdown_text.splitlines():
    line = raw_line.strip()
    if not line:
      flush_paragraph()
      flush_table()
      elements.append(('spacer', ''))
      continue

    image_match = re.search(r'!\[[^\]]*\]\(([^)]+)\)', line)
    if image_match:
      flush_paragraph()
      flush_table()
      elements.append(('image', image_match.group(1)))
      continue

    if line.startswith('# '):
      flush_paragraph()
      flush_table()
      elements.append(('heading1', line[2:]))
      continue

    if line.startswith('## '):
      flush_paragraph()
      flush_table()
      elements.append(('heading2', line[3:]))
      continue

    if line.startswith('|'):
      flush_paragraph()
      table_lines.append(line)
      continue

    if re.match(r'^(\d+\.\s|- )', line):
      flush_paragraph()
      flush_table()
      elements.append(('bullet', line))
      continue

    flush_table()
    paragraph_lines.append(line)

  flush_paragraph()
  flush_table()
  return elements


def _wrap_lines(draw, text, font, max_width):
  wrapped = []
  for paragraph in text.split('\n'):
    words = paragraph.split()
    if not words:
      wrapped.append('')
      continue
    current = words[0]
    for word in words[1:]:
      trial = f'{current} {word}'
      bbox = draw.textbbox((0, 0), trial, font=font)
      if bbox[2] - bbox[0] <= max_width:
        current = trial
      else:
        wrapped.append(current)
        current = word
    wrapped.append(current)
  return wrapped


def _table_lines(table_block):
  rows = []
  for line in table_block:
    cells = [cell.strip() for cell in line.strip('|').split('|')]
    if cells and all(cell and set(cell) <= {'-', ':'} for cell in cells):
      continue
    rows.append(cells)

  if not rows:
    return []

  column_count = max(len(row) for row in rows)
  widths = [0] * column_count
  for row in rows:
    row.extend([''] * (column_count - len(row)))
    for index, cell in enumerate(row):
      widths[index] = max(widths[index], len(cell))

  return [
      ' | '.join(cell.ljust(widths[index]) for index, cell in enumerate(row))
      for row in rows
  ]


def _render_markdown_pdf(markdown_path, pdf_path):
  page_size = (1654, 2339)
  margin = 96
  content_width = page_size[0] - 2 * margin
  body_font = _load_font(FONT_CANDIDATES, 26)
  heading_font = _load_font(FONT_CANDIDATES, 54)
  section_font = _load_font(FONT_CANDIDATES, 38)
  mono_font = _load_font(MONO_FONT_CANDIDATES, 22)

  def new_page():
    page = Image.new('RGB', page_size, color='white')
    return page, ImageDraw.Draw(page), margin

  def ensure_space(required_height):
    nonlocal page, draw, y
    if y + required_height > page_size[1] - margin:
      pages.append(page)
      page, draw, y = new_page()

  markdown_text = markdown_path.read_text(encoding='utf-8')
  elements = _markdown_elements(markdown_text)

  pages = []
  page, draw, y = new_page()

  for kind, value in elements:
    if kind == 'spacer':
      y += 18
      continue

    if kind == 'heading1':
      lines = _wrap_lines(draw, value, heading_font, content_width)
      height = 30 + len(lines) * 68
      ensure_space(height)
      for line in lines:
        draw.text((margin, y), line, fill=(16, 37, 66), font=heading_font)
        y += 64
      y += 10
      draw.line((margin, y, margin + content_width, y), fill=(212, 106, 61), width=5)
      y += 30
      continue

    if kind == 'heading2':
      lines = _wrap_lines(draw, value, section_font, content_width)
      height = 20 + len(lines) * 46
      ensure_space(height)
      y += 12
      for line in lines:
        draw.text((margin, y), line, fill=(16, 37, 66), font=section_font)
        y += 42
      y += 6
      continue

    if kind in {'paragraph', 'bullet'}:
      prefix = ''
      if kind == 'bullet':
        prefix = '- '
        value = re.sub(r'^(\d+\.\s|- )', '', value)
      wrapped = _wrap_lines(draw, prefix + value, body_font, content_width)
      height = len(wrapped) * 34 + 8
      ensure_space(height)
      for line in wrapped:
        draw.text((margin, y), line, fill=(30, 36, 48), font=body_font)
        y += 32
      y += 8
      continue

    if kind == 'table':
      lines = _table_lines(value)
      height = len(lines) * 30 + 14
      ensure_space(height)
      draw.rectangle((margin - 10, y - 6, margin + content_width, y + height - 2), outline=(214, 219, 230), width=2)
      for line in lines:
        draw.text((margin, y), line, fill=(45, 49, 58), font=mono_font)
        y += 28
      y += 10
      continue

    if kind == 'image':
      image_path = (RESULTS_DIR / value).resolve()
      if not image_path.exists():
        continue
      image = Image.open(image_path).convert('RGB')
      available_height = page_size[1] - y - margin
      if available_height < 420:
        pages.append(page)
        page, draw, y = new_page()
        available_height = page_size[1] - y - margin
      scale = min(content_width / image.width, min(available_height, 980) / image.height)
      resized = image.resize(
          (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
          resample=Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS,
      )
      x = margin + (content_width - resized.width) // 2
      page.paste(resized, (x, y))
      y += resized.height + 24

  pages.append(page)
  pages[0].save(pdf_path, save_all=True, append_images=pages[1:])


def _should_skip(path):
  skip_names = {'__pycache__', '.ipynb_checkpoints', '.jupyter_config', '.jupyter_data', '.jupyter_runtime'}
  if any(part in skip_names for part in path.parts):
    return True
  if path.name == 'writeup.html' or path.name.endswith('_test.pdf') or '_copy.' in path.name:
    return True
  return False


def package_submission():
  archive_path = ROOT_DIR / 'submission.zip'
  if archive_path.exists():
    archive_path.unlink()

  include_paths = [
      ROOT_DIR / 'build_submission.py',
      ROOT_DIR / 'zip_submission.py',
      ROOT_DIR / 'code',
      ROOT_DIR / 'results',
  ]

  with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for include_path in include_paths:
      if include_path.is_dir():
        for file_path in include_path.rglob('*'):
          if file_path.is_dir() or _should_skip(file_path.relative_to(ROOT_DIR)):
            continue
          archive.write(file_path, file_path.relative_to(ROOT_DIR))
      else:
        archive.write(include_path, include_path.relative_to(ROOT_DIR))


def main():
  build_assets(force='--refresh-assets' in sys.argv)
  build_html()
  build_pdf()
  package_submission()


if __name__ == '__main__':
  main()
