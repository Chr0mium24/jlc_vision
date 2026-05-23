# /// script
# dependencies = [
#   "fastapi>=0.115.0",
#   "pyyaml>=6.0.0",
#   "uvicorn>=0.30.0",
# ]
# ///

from __future__ import annotations

import argparse
import mimetypes
import webbrowser
from pathlib import Path
from urllib.parse import quote, unquote

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from yolo_classes import write_dataset_yaml


PROJECT_DIR = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class LabelPayload(BaseModel):
    path: str
    text: str = ""


class RejectPayload(BaseModel):
    imagePath: str
    labelPath: str | None = None


def path_parts(path: Path) -> tuple[str, ...]:
    return tuple(part for part in path.as_posix().split("/") if part)


def key_for(split: str, stem: str) -> str:
    return f"{split or 'other'}/{stem}"


def is_relative_safe(rel_path: str) -> bool:
    path = Path(unquote(rel_path))
    return not path.is_absolute() and ".." not in path_parts(path)


def safe_dataset_path(root: Path, rel_path: str) -> Path:
    if not is_relative_safe(rel_path):
        raise HTTPException(status_code=400, detail="unsafe path")
    path = (root / unquote(rel_path)).resolve()
    root = root.resolve()
    if path != root and root not in path.parents:
        raise HTTPException(status_code=400, detail="path escapes dataset root")
    return path


def label_path_for(image_path: Path, dataset_root: Path, split: str) -> Path:
    return dataset_root / "labels" / split / f"{image_path.stem}.txt"


def image_entries(dataset_root: Path) -> list[dict[str, object]]:
    images_root = dataset_root / "images"
    if not images_root.exists():
        return []

    entries: list[dict[str, object]] = []
    for image_path in sorted(images_root.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        rel_image = image_path.relative_to(dataset_root).as_posix()
        parts = image_path.relative_to(images_root).parts
        split = parts[0] if len(parts) >= 2 else "other"
        visible_split = split if split in {"train", "val"} else "other"
        label_path = label_path_for(image_path, dataset_root, split)
        label_rel = label_path.relative_to(dataset_root).as_posix()

        entries.append(
            {
                "name": image_path.name,
                "stem": image_path.stem,
                "split": visible_split,
                "rootParts": [],
                "key": key_for(split, image_path.stem),
                "relPath": rel_image,
                "imageUrl": f"/api/image?path={quote(rel_image)}",
                "labelRelPath": label_rel,
                "labelText": label_path.read_text(encoding="utf-8") if label_path.exists() else "",
                "hasLabelFile": label_path.exists(),
            }
        )

    order = {"train": 0, "val": 1, "other": 2}
    entries.sort(key=lambda item: (order.get(str(item["split"]), 3), str(item["relPath"])))
    return entries


def assert_label_path(dataset_root: Path, label_path: Path) -> None:
    label_root = (dataset_root / "labels").resolve()
    resolved = label_path.resolve()
    if label_path.suffix != ".txt" or (resolved != label_root and label_root not in resolved.parents):
        raise HTTPException(status_code=400, detail="label path must be under labels/*.txt")


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 10000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise HTTPException(status_code=409, detail=f"cannot find free filename for {path.name}")


def move_to_rejected(dataset_root: Path, source: Path, kind: str, split: str) -> str | None:
    if not source.exists():
        return None
    target = unique_path(dataset_root / "rejected" / kind / split / source.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    source.replace(target)
    return target.relative_to(dataset_root).as_posix()


def create_app(dataset_root: Path) -> FastAPI:
    dataset_root = dataset_root.resolve()
    app = FastAPI(title="JLC Segmentation Labeler", version="0.1.0")
    app.state.dataset_root = dataset_root

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {"ok": True, "datasetRoot": str(dataset_root)}

    @app.get("/api/dataset")
    def dataset() -> dict[str, object]:
        dataset_root.mkdir(parents=True, exist_ok=True)
        return {"datasetRoot": str(dataset_root), "images": image_entries(dataset_root)}

    @app.get("/api/image")
    def image(path: str = Query(...)) -> FileResponse:
        image_path = safe_dataset_path(dataset_root, path)
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS or not image_path.is_file():
            raise HTTPException(status_code=404, detail="image not found")
        media_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
        return FileResponse(image_path, media_type=media_type)

    @app.post("/api/labels")
    def save_label(payload: LabelPayload) -> dict[str, object]:
        label_path = safe_dataset_path(dataset_root, payload.path)
        assert_label_path(dataset_root, label_path)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(payload.text, encoding="utf-8")
        return {"ok": True, "path": label_path.relative_to(dataset_root).as_posix()}

    @app.post("/api/reject")
    def reject_sample(payload: RejectPayload) -> dict[str, object]:
        image_path = safe_dataset_path(dataset_root, payload.imagePath)
        image_root = (dataset_root / "images").resolve()
        resolved_image = image_path.resolve()
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS or image_root not in resolved_image.parents:
            raise HTTPException(status_code=400, detail="image path must be under images/*")
        if not image_path.is_file():
            raise HTTPException(status_code=404, detail="image not found")

        image_parts = image_path.relative_to(image_root).parts
        split = image_parts[0] if len(image_parts) >= 2 else "other"
        label_path = safe_dataset_path(dataset_root, payload.labelPath) if payload.labelPath else label_path_for(image_path, dataset_root, split)
        assert_label_path(dataset_root, label_path)

        moved_image = move_to_rejected(dataset_root, image_path, "images", split)
        moved_label = move_to_rejected(dataset_root, label_path, "labels", split)
        return {"ok": True, "image": moved_image, "label": moved_label}

    app.mount("/", StaticFiles(directory=PROJECT_DIR, html=True), name="labeler")
    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve the HTML segmentation labeler through FastAPI.")
    parser.add_argument("--dataset", type=Path, default=Path("manual_dataset"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--data-name", default="manual_dataset.yaml")
    parser.add_argument("--open", action="store_true", help="open the FastAPI labeler page in the default browser")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset_root = args.dataset.resolve()
    dataset_root.mkdir(parents=True, exist_ok=True)
    write_dataset_yaml(dataset_root.parent / args.data_name, dataset_root)

    app = create_app(dataset_root)
    url = f"http://{args.host}:{args.port}/segmentation_labeler.html?source=backend"
    print(f"FastAPI labeler: {url}")
    print(f"dataset root: {dataset_root}")
    if args.open:
        webbrowser.open(url)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
