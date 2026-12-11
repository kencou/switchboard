from __future__ import annotations

from adapters.discord_adapter import split_message


def test_short_text_is_one_chunk() -> None:
    assert split_message("hello") == ["hello"]


def test_splits_on_paragraph_before_limit() -> None:
    text = "a" * 30 + "\n\n" + "b" * 30

    assert split_message(text, limit=40) == ["a" * 30, "b" * 30]


def test_hard_splits_text_without_breaks() -> None:
    chunks = split_message("x" * 95, limit=40)

    assert [len(c) for c in chunks] == [40, 40, 15]
