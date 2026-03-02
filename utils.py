from pathlib import Path
from typing import Dict, List, Tuple
import random


def parse_edge_id(filename: str) -> str:
    """
    filename stem format:
      boxID_sampleIdx_edgeIdx_cameraAngle  (underscore-separated)
    edge_id = first 3 tokens.
    """
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Filename '{filename}' does not match expected pattern.")
    return "_".join(parts[:3])


def grouped_split_by_edge_id(
    image_paths: List[str],
    mask_paths: List[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, Tuple[List[str], List[str]]]:
    """
    Splits by unique edge_id so that all angles of the same edge go to the same split.
    Returns: {'train': (imgs, msks), 'val': (...), 'test': (...)}
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    if len(image_paths) != len(mask_paths):
        raise ValueError("image_paths and mask_paths must be same length.")

    # Group pairs by edge_id
    groups: Dict[str, List[Tuple[str, str]]] = {}
    for img, msk in zip(image_paths, mask_paths):
        edge_id = parse_edge_id(Path(img).name)
        groups.setdefault(edge_id, []).append((img, msk))

    edge_ids = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(edge_ids)

    n = len(edge_ids)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    # remainder goes to test
    n_test = n - n_train - n_val

    train_ids = set(edge_ids[:n_train])
    val_ids = set(edge_ids[n_train:n_train + n_val])
    test_ids = set(edge_ids[n_train + n_val:])

    def flatten(ids_set: set[str]) -> Tuple[List[str], List[str]]:
        imgs: List[str] = []
        msks: List[str] = []
        for eid in ids_set:
            for img, msk in groups[eid]:
                imgs.append(img)
                msks.append(msk)
        return imgs, msks

    return {
        "train": flatten(train_ids),
        "val": flatten(val_ids),
        "test": flatten(test_ids),
    }