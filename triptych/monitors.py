"""Decide which wall goes on which monitor."""


def monitor_key(name, x, y):
    """Two identical projectors share a name, so the position is included."""
    return f"{name}@{x},{y}"


def assign(choices, keys, controller):
    """Return a monitor index (or None) for each wall.

    choices: for each wall, a chosen monitor key, or "" for automatic.
    keys: the key of every connected monitor, in the system's order.
    controller: index of the monitor showing the controls.

    Automatic walls take free monitors in order. The controller's monitor is used
    last, and never when it is the only monitor.
    """
    result = [None] * len(choices)
    used = set()
    for wall, choice in enumerate(choices):
        if choice in keys and keys.index(choice) not in used:
            result[wall] = keys.index(choice)
            used.add(result[wall])
    if len(keys) < 2:
        return result
    free = [i for i in range(len(keys)) if i not in used]
    waiting = [w for w, r in enumerate(result) if r is None]
    if len(free) > len(waiting) and controller in free:
        free.remove(controller)
    elif len(free) < len(waiting) and controller in free:
        free.remove(controller)  # not enough anyway, so keep the controls visible
    for wall, monitor in zip(waiting, free):
        result[wall] = monitor
    return result
