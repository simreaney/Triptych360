"""3Dconnexion SpaceMouse input. The app works normally without one."""
import logging

log = logging.getLogger(__name__)
DEAD_ZONE = 0.01


class SpaceMouse:
    def __init__(self):
        self._device = None
        self.problem = ""
        try:
            import pyspacemouse
            self._device = pyspacemouse.open()
        except Exception as e:  # the library raises many kinds of error
            self.problem = str(e) or type(e).__name__
            log.info("SpaceMouse not available: %s", self.problem)

    @property
    def connected(self):
        return self._device is not None

    def read(self):
        """Latest (x, y, z, roll, pitch), or None when idle or missing."""
        if self._device is None:
            return None
        try:
            # Several reports can arrive between ticks. Use them all, or it lags.
            state = self._device.read()
            for _ in range(20):
                stamp = state.t
                state = self._device.read()
                if state.t == stamp:
                    break
        except Exception as e:
            self.problem = str(e) or type(e).__name__
            log.warning("SpaceMouse disconnected: %s", self.problem)
            self._device = None
            return None
        axes = tuple(v if abs(v) > DEAD_ZONE else 0.0
                     for v in (state.x, state.y, state.z, state.roll, state.pitch))
        return axes if any(axes) else None

    def close(self):
        if self._device is not None:
            try:
                self._device.close()
            except Exception as e:
                log.info("SpaceMouse did not close cleanly: %s", e)
            self._device = None
