# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_START_SIDE: a decode forward's bookkeeping beside its first layer.

Before its first layer a stage writes three words its next commit reads, and
the first stage also hashes the six tokens and asks the reader for their Engram
rows. Nothing of that is read by the first layer, so it need not run first.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch

# A request's decode step: its last token and five drafts.
DECODE_ROWS = 6


class StartSide:
    """Launches of one forward on a stream of their own, joined once.

    What the block reads must be written before it and stay unwritten until the
    join; what it allocates belongs to the side stream and is not handed out.
    """

    def __init__(self, stream: torch.cuda.Stream | None = None) -> None:
        self.stream = torch.cuda.Stream() if stream is None else stream
        self._open: torch.cuda.Event | None = None

    @contextmanager
    def beside(self) -> Iterator[None]:
        if self._open is not None:
            raise RuntimeError("the previous forward's side launches were not joined")
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            yield
            self._open = self.stream.record_event()

    def join(self) -> None:
        """The current stream goes on after the side launches; free if joined."""
        if self._open is not None:
            torch.cuda.current_stream().wait_event(self._open)
            self._open = None
