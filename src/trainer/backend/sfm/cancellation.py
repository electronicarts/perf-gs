# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from threading import Event


class ReconstructionCancelledError(RuntimeError):
    """The reconstruction was stopped at a work boundary."""


def check_cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ReconstructionCancelledError("reconstruction cancelled")
