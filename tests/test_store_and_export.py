"""The store (SQLite + images), deleting and duplicating runs, and the exported zip."""

import io
import json
import zipfile

import pytest
from conftest import make_config

from workspace.exporter import build_export
from workspace.models import Box, Decision, Sample
from workspace.store import OldDataError, Store


def add_samples(store, run_id, count=3):
    for i in range(count):
        sample = Sample(f"sample_{i:04d}", i, 320, 240, [Box("mug", [10, 20, 60, 90], 1.0), Box("can", [100, 50, 130, 120], 0.4)],
                        {"strength.lighting": 0.7}, {"objects": ["red mug", "grey can"]})
        store.save_sample(run_id, sample, b"\x89PNG fake " + bytes([i]))


def test_samples_and_decisions_round_trip(store):
    run_id = store.create_run(make_config())
    add_samples(store, run_id)
    assert [s.sample_id for s in store.list_samples(run_id)] == ["sample_0000", "sample_0001", "sample_0002"]
    assert store.get_sample(run_id, "sample_0001").params == {"strength.lighting": 0.7}
    assert store.get_decision(run_id, "sample_0000") == Decision("sample_0000")  # not decided yet
    store.save_decision(run_id, Decision("sample_0000", False, [Box("bowl", [1, 2, 30, 40])]))
    store.save_decision(run_id, Decision("sample_0000", True, [Box("bowl", [1, 2, 30, 40])]))  # changed your mind
    assert store.list_decisions(run_id) == {"sample_0000": Decision("sample_0000", True, [Box("bowl", [1, 2, 30, 40])])}


def test_deleting_a_run_removes_its_rows_and_images(store):
    keep, gone = store.create_run(make_config()), store.create_run(make_config())
    for run_id in (keep, gone):
        add_samples(store, run_id)
        store.save_decision(run_id, Decision("sample_0000", True))
    store.delete_run(gone)
    assert store.get_run(gone) is None and store.list_samples(gone) == [] and store.list_decisions(gone) == {}
    assert not store.run_dir(gone).exists()
    assert len(store.list_samples(keep)) == 3 and store.run_dir(keep).exists()


def test_an_older_data_folder_is_refused(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "workspace.db")
    db.execute("CREATE TABLE runs (run_id TEXT)")
    db.execute("PRAGMA user_version = 3")
    db.commit()
    db.close()
    with pytest.raises(OldDataError):
        Store(tmp_path)


def test_the_export_holds_only_accepted_images_with_boxes_and_your_labels(store):
    run_id = store.create_run(make_config())
    add_samples(store, run_id)
    store.save_decision(run_id, Decision("sample_0000", True, [Box("chipped white bowl", [200, 100, 260, 150])], {1: "soda can"}))
    store.save_decision(run_id, Decision("sample_0001", False))
    store.save_decision(run_id, Decision("sample_0002", True))
    archive = zipfile.ZipFile(io.BytesIO(build_export(store, run_id)))
    assert sorted(archive.namelist()) == ["annotations.json", "images/sample_0000.png", "images/sample_0002.png"]
    coco = json.loads(archive.read("annotations.json"))
    assert set(coco) == {"images", "annotations", "categories"}
    assert coco["categories"] == [{"id": 1, "name": "mug"}, {"id": 2, "name": "soda can"}, {"id": 3, "name": "chipped white bowl"},
                                  {"id": 4, "name": "can"}]  # the labels used, in the order they first appear
    assert [i["file_name"] for i in coco["images"]] == ["images/sample_0000.png", "images/sample_0002.png"]
    first = [a for a in coco["annotations"] if a["image_id"] == 1]
    assert [(a["category_id"], a["bbox"]) for a in first] == [(1, [10, 20, 50, 70]), (2, [100, 50, 30, 70]), (3, [200, 100, 60, 50])]
    assert set(first[0]) == {"id", "image_id", "category_id", "bbox", "area", "iscrowd"}  # nothing else
    assert len(coco["annotations"]) == 5 and len({a["id"] for a in coco["annotations"]}) == 5


def test_a_duplicate_copies_images_boxes_labels_and_decisions(store):
    run_id = store.create_run(make_config())
    add_samples(store, run_id)
    store.save_decision(run_id, Decision("sample_0000", True, [Box("cup", [1, 2, 30, 40])], {0: "red mug"}))
    store.set_status(run_id, "finalized")
    copy_id = store.duplicate_run(run_id)
    copy = store.get_run(copy_id)
    assert copy["status"] == "review" and copy["config"].name == "Test run (copy)" and copy["config"].seed == 42
    assert store.list_samples(copy_id) == store.list_samples(run_id)
    assert store.list_decisions(copy_id) == store.list_decisions(run_id)
    assert sorted(p.name for p in store.run_dir(copy_id).glob("*.png")) == ["sample_0000.png", "sample_0001.png", "sample_0002.png"]
    store.save_decision(copy_id, Decision("sample_0000", False))  # editing the copy leaves the original alone
    assert store.get_decision(run_id, "sample_0000").accepted is True and store.get_run(run_id)["status"] == "finalized"


def test_a_phase5_data_folder_gains_the_labels_column(tmp_path):
    import sqlite3

    store = Store(tmp_path)
    run_id = store.create_run(make_config())
    store.save_decision(run_id, Decision("sample_0000", True))
    db = sqlite3.connect(tmp_path / "workspace.db")
    db.execute("ALTER TABLE decisions DROP COLUMN labels_json")
    db.execute("PRAGMA user_version = 5")
    db.commit()
    db.close()
    assert Store(tmp_path).get_decision(run_id, "sample_0000") == Decision("sample_0000", True)
