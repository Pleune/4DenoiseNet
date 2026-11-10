"""`torch.utils.data` slice: Dataset / DataLoader / Subset (test-only stub).

The real torch stacks per-sample list members along a new leading axis, which is
what trainer.py/user.py dereference as `batch[0]`.  `_collate` reproduces that.
"""
import numpy as _np


class Dataset(object):
    def __getitem__(self, index):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError


class Subset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]

    def __len__(self):
        return len(self.indices)


class DataLoader(object):
    def __init__(self, dataset, batch_size=1, shuffle=False,
                 num_workers=0, pin_memory=False, drop_last=False,
                 collate_fn=None, sampler=None, **kwargs):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.sampler = sampler
        self._rng = _np.random.RandomState(0)

    def __len__(self):
        n = len(self.dataset)
        if self.batch_size <= 0:
            return n
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        order = list(range(len(self.dataset)))
        if self.shuffle:
            self._rng.shuffle(order)
        for start in range(0, len(order), self.batch_size):
            chunk = order[start:start + self.batch_size]
            if len(chunk) < self.batch_size and self.drop_last:
                continue
            scans = [self.dataset[i] for i in chunk]
            if self.collate_fn is not None:
                yield self.collate_fn(scans)
                continue
            yield _collate(scans)


def _stack_item(values):
    first = values[0]
    if isinstance(first, str):
        return list(values)
    if isinstance(first, (int, float, bool)) or first is None:
        return _np.array(values)
    try:
        arrs = [_np.asarray(v) for v in values]
    except Exception:
        return list(values)
    if arrs[0].dtype == object or any(a.shape != arrs[0].shape for a in arrs):
        return list(values)
    return _np.stack(arrs, axis=0)


def _collate(scans):
    out = []
    for m in range(len(scans[0])):
        out.append(_stack_item([s[m] for s in scans]))
    return tuple(out)


default_collate = _collate
