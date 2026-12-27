from triptych.monitors import assign


def test_automatic_uses_system_order():
    assert assign(["", "", ""], ["a", "b", "c"], 0) == [0, 1, 2]


def test_automatic_avoids_the_controls_when_there_is_a_spare():
    assert assign(["", "", ""], ["a", "b", "c", "d"], 0) == [1, 2, 3]


def test_choices_come_first():
    assert assign(["c", "", "a"], ["a", "b", "c"], 0) == [2, 1, 0]


def test_same_monitor_chosen_twice():
    assert assign(["b", "b"], ["a", "b", "c"], 0) == [1, 2]


def test_too_few_monitors_keeps_the_controls_visible():
    assert assign(["", "", ""], ["a", "b"], 0) == [1, None, None]


def test_single_or_missing_monitor():
    assert assign(["", ""], ["a"], 0) == [None, None]
    assert assign(["gone", ""], ["a", "b"], 0) == [0, 1]
