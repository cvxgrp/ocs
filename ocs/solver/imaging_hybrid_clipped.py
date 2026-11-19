"""Guarded return-only clipping; optimizer and original problem are unchanged."""
from .imaging_hybrid_resident70 import ResidentHybrid70
from .imaging_return_clip import select


class ClippedResidentHybrid(ResidentHybrid70):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.return_clip_history = []

    def _candidate(self, state):
        raw = super()._candidate(state)
        point, record = select(raw[0], self.objective)
        self.return_clip_history.append(record)
        # The actual accepted/returned point is replaced, never the optimizer
        # state or witness. The complete original assessment still decides.
        return point, raw[1], raw[2], raw[3]
