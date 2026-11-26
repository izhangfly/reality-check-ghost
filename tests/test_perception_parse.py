import pytest

from rc.perception.parse import grounded_text, parse, parse_instruction

CASES = [
    ("put the red cup on the blue plate", ("red cup", "blue plate", "place")),
    ("Put the red cup on the blue plate.", ("red cup", "blue plate", "place")),
    ("stack the green cup on the red one", ("green cup", "red cup", "stack")),
    ("Stack the green cup on top of the red cup", ("green cup", "red cup", "stack")),
    ("put the green cup onto the red cup", ("green cup", "red cup", "stack")),
    ("tip over the blue cup", ("blue cup", None, "tip")),
    ("tip the blue cup over", ("blue cup", None, "tip")),
    ("Knock the yellow bottle over", ("yellow bottle", None, "tip")),
    ("lift the milk", ("milk carton", None, "lift")),
    ("lift up the bottle", ("bottle", None, "lift")),
    ("lift the cereal box", ("cereal box", None, "lift")),
    ("Lift the bread", ("bread", None, "lift")),
    ("lift the can", ("can", None, "lift")),
    ("move the cube into the green bin", ("cube", "green bin", "bin")),
    ("Place the orange cube inside the purple bin", ("orange cube", "purple bin", "bin")),
    ("put the cube in the bin", ("cube", "bin", "bin")),
    ("place the lemon on the white plate", ("lemon", "white plate", "place")),
    ("Put the yellow lemon in the bowl", ("yellow lemon", "bowl", "place")),
    ("pick up the red cup", ("red cup", None, "pick")),
    ("pick the red cup up", ("red cup", None, "pick")),
    ("Pick up the red cup and place it on the blue plate", ("red cup", "blue plate", "place")),
    ("grab the can", ("can", None, "pick")),
    ("move the red mug next to the blue plate", ("red cup", "blue plate", "place")),
    ("put the bread on the plate", ("bread", "plate", "place")),
    ("place the pink cup on the black coaster", ("pink cup", "black coaster", "place")),
]


@pytest.mark.parametrize("instr,expected", CASES)
def test_parse_phrasings(instr, expected):
    assert parse(instr) == expected


def test_parse_unknown_noun_is_not_known():
    p = parse_instruction("place the lemon on the white plate")
    assert p.target.noun == "lemon" and not p.target.known
    assert p.destination.known and p.destination.color == "white"


def test_parse_empty_and_garbage():
    assert parse("") == ("", None, "unknown")
    t, d, f = parse("do the thing")
    assert d is None and f == "unknown"


def test_grounded_text():
    assert grounded_text("red cup", "green plate", "place") == "pick [red cup] -> place on [green plate]"
    assert grounded_text("cube", "green bin", "bin") == "pick [cube] -> place into [green bin]"
    assert grounded_text("blue cup", None, "tip") == "tip over [blue cup]"
