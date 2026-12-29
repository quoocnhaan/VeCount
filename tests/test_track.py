"""Run from the repo root:  .venv\\Scripts\\python -m pytest"""
from track import LineCounter

LINE = (0, 100, 200, 100)  # horizontal, from x=0 to x=200


def walk(counter, points, track_id=1, names=None):
    """Move a 20x20 box so that its centre visits each point, one per frame."""
    for i, (x, y) in enumerate(points):
        name = names[i] if names else "car"
        counter.update([(x - 10, y - 10, x + 10, y + 10, track_id, 0.9, name)])


def test_direction():
    counter = LineCounter(LINE)
    walk(counter, [(50, 80), (50, 120)], track_id=1)
    walk(counter, [(50, 120), (50, 80)], track_id=2)
    assert counter.counts() == {("car", "down"): 1, ("car", "up"): 1}

    counter = LineCounter((100, 0, 100, 200))  # vertical
    walk(counter, [(80, 50), (120, 50)], track_id=1)
    walk(counter, [(120, 50), (80, 50)], track_id=2)
    assert counter.counts() == {("car", "right"): 1, ("car", "left"): 1}


def test_drawing_the_line_backwards_changes_nothing():
    counter = LineCounter((200, 100, 0, 100))
    walk(counter, [(50, 80), (50, 120)])
    assert counter.counts() == {("car", "down"): 1}


def test_each_id_counts_once_even_if_it_wobbles_on_the_line():
    counter = LineCounter(LINE)
    walk(counter, [(50, 90), (50, 100), (50, 99), (50, 101), (50, 90), (50, 130)])
    assert counter.counts() == {("car", "down"): 1}


def test_no_count_without_a_real_crossing():
    counter = LineCounter(LINE)
    walk(counter, [(50, 80), (50, 95)], track_id=1)      # stops before the line
    walk(counter, [(300, 80), (300, 120)], track_id=2)   # passes beyond its end
    walk(counter, [(50, 120)], track_id=3)               # first seen past the line
    assert counter.counts() == {}


def test_crossing_while_hidden_still_counts():
    counter = LineCounter(LINE)
    walk(counter, [(50, 80)])
    counter.update([])
    counter.update([])
    walk(counter, [(50, 130)])
    assert counter.counts() == {("car", "down"): 1}


def test_class_is_the_most_frequent_one_of_the_whole_track():
    counter = LineCounter(LINE)
    walk(counter, [(50, 80), (50, 120), (50, 140), (50, 160)], names=["car", "car", "bus", "bus"])
    walk(counter, [(50, 180)], names=["bus"])
    assert counter.counts() == {("bus", "down"): 1}


def test_crossing_inside_an_ignored_region_is_not_counted():
    counter = LineCounter(LINE, ignored=[(0, 50, 100, 150)])
    walk(counter, [(50, 80), (50, 120)], track_id=1)
    walk(counter, [(150, 80), (150, 120)], track_id=2)
    assert counter.counts() == {("car", "down"): 1}
