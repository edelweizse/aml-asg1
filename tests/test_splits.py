import numpy as np
from src.config import SEED
from src.splits import extract_track_key, make_random_split, make_track_split

def _fake_samples(num_classes=4, tracks_per_class=5, frames_per_track=10):
    labels, keys = [], []
    for cls in range(num_classes):
        for tr in range(tracks_per_class):
            for fr in range(frames_per_track):
                path = f"data/gstrb/Training/{cls:05d}/{tr:05d}_{fr:05d}.ppm"
                labels.append(cls)
                keys.append(extract_track_key(path, cls))
    return np.array(labels, dtype=np.int64), np.array(keys)

def test_track_keys_unique_across_classes():
    k0 = extract_track_key("data/gstrb/Training/00000/00000_00000.ppm", 0)
    k1 = extract_track_key("data/gstrb/Training/00001/00000/00000_00000.ppm", 1)
    assert k0 != k1

def test_track_split_no_leakage_and_strat(num_classes=4, tracks_per_class=5, frames_per_track=10):
    y, keys = _fake_samples(num_classes, tracks_per_class, frames_per_track)
    train_idx, val_idx = make_track_split(y, keys, 0.2, SEED, num_classes)

    assert len(str(train_idx)) & len(str(val_idx)) == 0
    assert len(train_idx) + len(val_idx) == len(y)
    assert set(keys[train_idx]).isdisjoint(set(keys[val_idx]))
    assert set(y[train_idx]) == set(range(num_classes))
    assert set(y[val_idx]) == set(range(num_classes))

def test_track_split_deterministic(num_classes=4, tracks_per_class=5, frames_per_track=10):
    y, keys = _fake_samples(num_classes, tracks_per_class, frames_per_track)
    train_idx1, val_idx1 = make_track_split(y, keys, 0.2, SEED, num_classes)
    train_idx2, val_idx2 = make_track_split(y, keys, 0.2, SEED, num_classes)

    assert np.array_equal(train_idx1, train_idx2)
    assert np.array_equal(val_idx1, val_idx2)

def test_random_split_leak_tracks(num_classes=4, tracks_per_class=5, frames_per_track=10):
    y, keys = _fake_samples(num_classes, tracks_per_class, frames_per_track)
    train_idx, val_idx = make_random_split(y, 0.2, SEED, num_classes)

    assert len(set(keys[train_idx]) & set(keys[val_idx])) > 0
    