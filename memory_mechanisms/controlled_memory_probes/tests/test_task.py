"""Correctness tests for the synthetic overwrite probe generator."""
from controlled_memory_probes.task import make_probe_batch


def replay_latest(input_ids, query_positions, n_keys):
    """Recompute the latest value written for the queried keys from token ids."""
    tokens = input_ids.tolist()
    split = None
    for idx, token in enumerate(tokens):
        if n_keys <= token < 2 * n_keys:
            split = idx
            break
    assert split is not None and split % 2 == 0
    latest = {}
    for pos in range(0, split, 2):
        key, value_token = tokens[pos], tokens[pos + 1]
        latest[key] = value_token - 2 * n_keys
    return [latest[tokens[q] - n_keys] for q in query_positions]


def test_probe_shapes_and_latest_value_targets():
    batch = make_probe_batch(n_samples=8, n_keys=6, n_values=5, p_conflict=0.5, seed=3)
    assert batch.input_ids.shape[0] == 8
    assert batch.targets.shape == (8, 6)
    assert batch.overwritten.shape == (8, 6)
    assert batch.stale_mask.shape == (8, 6, 5)
    assert int(batch.input_ids.max()) < 2 * 6 + 5
    for i in range(8):
        expected = replay_latest(batch.input_ids[i], batch.query_positions[i], 6)
        assert batch.targets[i].tolist() == expected
        assert int(batch.overwritten[i].sum()) > 0
        for j in range(6):
            target = int(batch.targets[i, j])
            if batch.overwritten[i, j]:
                assert not bool(batch.stale_mask[i, j, target])
            else:
                assert not bool(batch.stale_mask[i, j].any())


def test_zero_conflict_has_no_overwrites():
    batch = make_probe_batch(n_samples=4, n_keys=5, n_values=4, p_conflict=0.0, seed=1)
    assert not bool(batch.overwritten.any())
    assert not bool(batch.stale_mask.any())
    assert batch.input_ids.shape[1] == 2 * 5 + 5
