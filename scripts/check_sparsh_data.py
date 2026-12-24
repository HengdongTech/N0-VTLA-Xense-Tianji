"""CPU regression for canonical Sparsh timestamps, prompts and action validity."""
import dataclasses
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from n0vtla.models import tokenizer
from n0vtla.training import config, data_loader


def check(root: Path, *, lazy: bool):
    train = config.get_config("vtla_sparsh_tactile_posttrain")
    key = "observation.image." + train.model.tactile_view_keys[0]
    meta = root / "meta"
    meta.mkdir(parents=True)
    (root / "data").mkdir()
    times = [[0, .02, .05, .11, .20, .50], [0, .04, .08, .16]]
    n = sum(map(len, times))
    (meta / "info.json").write_text(json.dumps({
        "fps": 30, "total_frames": n, "features": {key: {"dtype": "video"}},
        "data_path": "data/{episode_index}.parquet" if lazy else "data/{file_index}.parquet",
    }))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "lift peg"}))
    (meta / "episodes.jsonl").write_text("\n".join(
        json.dumps({"episode_index": i, "length": len(t)}) for i, t in enumerate(times)
    ))
    for i, ts in enumerate(times):
        count = len(ts)
        pq.write_table(pa.table({
            "episode_index": [i] * count, "task_index": [0] * count, "timestamp": ts,
            "observation.state": np.zeros((count, 32)).tolist(),
            "action": np.zeros((count, 32)).tolist(),
            "action_mask": [(np.arange(32) < 10).tolist()] * count,
        }), root / "data" / f"{i}.parquet")
    cache = root / "cache" / root.name
    cache.mkdir(parents=True)
    np.save(cache / f"{key}.npy", np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None], (n, 40, 70, 3)))

    with patch.object(tokenizer, "PaligemmaTokenizer") as tok:
        tok.return_value.tokenize.return_value = (np.array([1]), np.array([True]))
        data = dataclasses.replace(train.data, repo_id=str(root)).create(root, train.model)
        data = dataclasses.replace(data, precomputed_video_root=str(root / "cache"))
        ds = data_loader.create_torch_dataset(data, 50, train.model)
        for idx, expected in [(4, [0, 4, 3]), (7, [6, 7, 6]), (9, [6, 9, 7])]:
            np.testing.assert_array_equal((ds[idx][key][:, 0, 0, 0] * 255).round(), expected)
        assert np.isclose(ds[4]["tactile_prev_dt_s"], .09)
        assert ds[5][key + "_prev_dropped"] and not ds[7][key + "_prev_dropped"]
        transformed = data_loader.transform_dataset(ds, data, skip_norm_stats=True)
        loader = data_loader.TorchDataLoader(
            data_loader.IndexFilteredDataset(transformed, [4, 9]), 2, framework="pytorch", num_batches=1
        )
        obs, actions = next(iter(data_loader.DataLoaderImpl(data, loader)))
        assert all(img.ndim == 4 for img in obs.images.values())
        pair = obs.images[train.model.tactile_view_keys[0] + ".sparsh6"]
        assert pair.shape == (2, 448, 256, 6)
        # Frame values equal frame indices. Check both the baseline reset and the channel order.
        np.testing.assert_array_equal(
            (np.asarray(pair[:, 0, 0, [0, 3]]) * 255).round(), [[131, 130], [130, 128]]
        )
        assert obs.action_loss_mask.shape == actions.shape == (2, 50, 32)
        assert obs.action_loss_mask.sum((1, 2)).tolist() == [20, 10]
        assert tok.return_value.tokenize.call_args.args[0] == "lift peg"
        try:
            transformed[5]
        except ValueError as exc:
            assert "Missing prev tactile frame" in str(exc)
        else:
            raise AssertionError("Stale history must be rejected")
    print(f"PASS  lazy={lazy} jitter, clamp, tie, episode reset, stale history, task and batched mask (20+10/3200)")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for mode in (True, False):
            check(Path(tmp) / str(mode), lazy=mode)
