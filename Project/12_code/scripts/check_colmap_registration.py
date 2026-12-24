import argparse
import json
import struct
from pathlib import Path


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}


def collect_images(input_dir: Path):
    return sorted(
        [path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS]
    )


def read_images_text(path: Path):
    names = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 10:
            names.append(parts[9])
    return names


def read_null_terminated_string(handle):
    chunks = []
    while True:
        char = handle.read(1)
        if not char:
            raise EOFError("Unexpected EOF while reading image name from images.bin")
        if char == b"\x00":
            return b"".join(chunks).decode("utf-8")
        chunks.append(char)


def read_images_binary(path: Path):
    names = []
    with path.open("rb") as handle:
        count_bytes = handle.read(8)
        if len(count_bytes) != 8:
            raise EOFError("Could not read registered-image count from images.bin")
        registered_count = struct.unpack("<Q", count_bytes)[0]
        header_struct = struct.Struct("<idddddddi")
        for _ in range(registered_count):
            header_bytes = handle.read(header_struct.size)
            if len(header_bytes) != header_struct.size:
                raise EOFError("Could not read image header from images.bin")
            header = header_struct.unpack(header_bytes)
            image_name = read_null_terminated_string(handle)
            names.append(image_name)
            points2d_count_bytes = handle.read(8)
            if len(points2d_count_bytes) != 8:
                raise EOFError("Could not read 2D-point count from images.bin")
            points2d_count = struct.unpack("<Q", points2d_count_bytes)[0]
            handle.seek(24 * points2d_count, 1)
    return names


def main():
    parser = argparse.ArgumentParser(
        description="Check whether a custom-scene COLMAP sparse model reaches the declared Stage 6 registration gate."
    )
    parser.add_argument(
        "scene_dir",
        type=Path,
        help="Scene root containing input/ and sparse/0/ (for example data/custom_scene).",
    )
    parser.add_argument(
        "--min-registration-ratio",
        type=float,
        default=0.95,
        help="Minimum registered/input ratio required to pass the Stage 6 gate.",
    )
    args = parser.parse_args()

    scene_dir = args.scene_dir.resolve()
    input_dir = scene_dir / "input"
    sparse_dir = scene_dir / "sparse" / "0"
    images_bin = sparse_dir / "images.bin"
    images_txt = sparse_dir / "images.txt"

    payload = {
        "scene_dir": str(scene_dir),
        "input_dir": str(input_dir),
        "sparse_dir": str(sparse_dir),
        "min_registration_ratio": args.min_registration_ratio,
        "auto_checks": {},
        "metrics": {},
        "notes": [],
    }

    if not input_dir.is_dir():
        payload["auto_checks"]["input_dir_exists"] = False
        payload["notes"].append(f"Missing input directory: {input_dir}")
        print(json.dumps(payload, indent=2))
        raise SystemExit(2)

    payload["auto_checks"]["input_dir_exists"] = True
    input_images = collect_images(input_dir)
    payload["metrics"]["input_image_count"] = len(input_images)
    if not input_images:
        payload["auto_checks"]["has_input_images"] = False
        payload["notes"].append("No supported image files found in the input directory.")
        print(json.dumps(payload, indent=2))
        raise SystemExit(3)

    payload["auto_checks"]["has_input_images"] = True

    registered_names = []
    payload["metrics"]["model_format"] = None
    if images_bin.is_file():
        payload["metrics"]["model_format"] = "binary"
        registered_names = read_images_binary(images_bin)
    elif images_txt.is_file():
        payload["metrics"]["model_format"] = "text"
        registered_names = read_images_text(images_txt)
    else:
        payload["auto_checks"]["sparse_model_present"] = False
        payload["notes"].append(
            f"Missing sparse model at {images_bin} or {images_txt}; run convert.py successfully first."
        )
        print(json.dumps(payload, indent=2))
        raise SystemExit(4)

    payload["auto_checks"]["sparse_model_present"] = True
    registered_set = set(registered_names)
    input_set = {path.name for path in input_images}
    intersection = sorted(input_set & registered_set)
    unexpected = sorted(registered_set - input_set)
    missing = sorted(input_set - registered_set)
    ratio = len(intersection) / len(input_images)

    payload["metrics"].update(
        {
            "registered_image_records": len(registered_names),
            "registered_unique_images": len(registered_set),
            "registered_input_images": len(intersection),
            "registration_ratio": round(ratio, 6),
            "missing_image_examples": missing[:10],
            "unexpected_registered_examples": unexpected[:10],
        }
    )
    payload["auto_checks"]["registration_ratio_passes"] = ratio >= args.min_registration_ratio
    payload["ready_for_pseudo_labels"] = payload["auto_checks"]["registration_ratio_passes"]

    if unexpected:
        payload["notes"].append(
            "Sparse model contains registered image names not present in input/; inspect the dataset layout."
        )
    if missing:
        payload["notes"].append(
            f"{len(missing)} input images were not registered into the sparse model."
        )
    if not payload["auto_checks"]["registration_ratio_passes"]:
        payload["notes"].append(
            f"Registration ratio {ratio:.4f} is below the declared Stage 6 gate of {args.min_registration_ratio:.2%}."
        )

    print(json.dumps(payload, indent=2))
    raise SystemExit(0 if payload["ready_for_pseudo_labels"] else 1)


if __name__ == "__main__":
    main()
