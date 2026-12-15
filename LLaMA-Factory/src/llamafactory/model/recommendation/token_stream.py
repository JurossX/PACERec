"""Generation-local CPU token history: one batched copy of new tokens per update."""
from contextlib import contextmanager
from contextvars import ContextVar


_readback = ContextVar("generation_token_readback", default=None)


class _SharedReadback:
    """Reuse an immutable generation input's already-copied token slice."""

    def __init__(self):
        self.input_ids = None
        self.start = self.end = 0
        self.rows = []
        self.copies = self.hits = 0

    def read(self, input_ids, start, end):
        if self.input_ids is input_ids and self.start <= start <= end <= self.end:
            self.hits += 1
            return [row[start - self.start:end - self.start] for row in self.rows]
        self.rows = input_ids[:, start:end].detach().cpu().tolist()
        self.input_ids, self.start, self.end = input_ids, start, end
        self.copies += 1
        return self.rows


@contextmanager
def shared_token_readback(enabled=True):
    """Share transfers only within this generate() call, including its processors."""
    cache = _SharedReadback() if enabled else None
    token = _readback.set(cache)
    try:
        yield cache
    finally:
        _readback.reset(token)


class IncrementalTokenRows:
    def __init__(self, start=0):
        self.start = start
        self.length = start
        self.rows = []
        self.last_input = None

    def update(self, input_ids):
        batch, length = input_ids.shape
        if (len(self.rows) != batch or length < self.length
                or (length == self.length and self.last_input is not input_ids)):
            self.rows = [[] for _ in range(batch)]
            self.length = min(self.start, length)
        if length > self.length:
            cache = _readback.get()
            new_rows = (cache.read(input_ids, self.length, length) if cache is not None
                        else input_ids[:, self.length:length].detach().cpu().tolist())
            for row, new in zip(self.rows, new_rows):
                row.extend(new)
            self.length = length
        self.last_input = input_ids
        return self.rows
