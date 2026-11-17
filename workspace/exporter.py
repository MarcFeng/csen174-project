"""Export: the accepted images and where each object is, nothing else.

    images/<sample_id>.png     every image you accepted
    annotations.json           COCO: images, one box per object ([x, y, width, height] in pixels) and its label

The boxes are the generator's, under any labels you gave them, plus any you drew. Labels are free
text, so the categories are the labels the accepted images use, numbered in the order they first
appear. `area` and `iscrowd` are there only because standard COCO loaders expect them. What the
image is used for downstream (features, encodings, what to learn from lighting or viewpoint) is the
visual policy's business, not this export's.
"""

import io
import json
import zipfile

from workspace.models import Box, Decision, Sample
from workspace.store import Store


def build_export(store: Store, run_id: str) -> bytes:
    decisions = store.list_decisions(run_id)
    accepted = [(s, decisions[s.sample_id]) for s in store.list_samples(run_id)
                if s.sample_id in decisions and decisions[s.sample_id].accepted]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for sample, _ in accepted:
            archive.write(store.image_path(run_id, sample.sample_id), f"images/{sample.sample_id}.png")
        archive.writestr("annotations.json", json.dumps(to_coco(accepted), indent=2))
    return buffer.getvalue()


def to_coco(accepted: list[tuple[Sample, Decision]]) -> dict:
    images, annotations, categories = [], [], {}
    for image_id, (sample, decision) in enumerate(accepted, start=1):
        images.append({"id": image_id, "file_name": f"images/{sample.sample_id}.png", "width": sample.width, "height": sample.height})
        for box in decision.boxes(sample):
            category = categories.setdefault(box.class_name, len(categories) + 1)
            annotations.append(_annotation(len(annotations) + 1, image_id, category, box))
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i, "name": name} for name, i in categories.items()],
    }


def _annotation(annotation_id: int, image_id: int, category_id: int, box: Box) -> dict:
    xmin, ymin, xmax, ymax = box.bbox
    return {"id": annotation_id, "image_id": image_id, "category_id": category_id,
            "bbox": [xmin, ymin, xmax - xmin, ymax - ymin], "area": box.area, "iscrowd": 0}
