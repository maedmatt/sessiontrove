"""Tests for :mod:`sessiontrove.search_query`."""

from __future__ import annotations

import pytest

from sessiontrove.search_query import (
    build_query_snippet,
    compile_query,
    extract_match_windows,
    find_match_spans,
    matches_query,
    parse_search_query,
)


def test_parse_search_query_splits_words_and_phrases() -> None:
    """Quoted phrases stay intact while loose words split case-insensitively."""
    assert parse_search_query('Retry "Rate Limit" retry') == ("retry", "rate limit")
    assert parse_search_query("don't fail") == ("don't", "fail")

    with pytest.raises(ValueError, match="must not be empty"):
        parse_search_query('  ""  ')


def test_matches_query_distinguishes_whole_words_from_word_prefixes() -> None:
    """Fallback matches word starts (deploy finds deployed) without mid-word noise."""
    deploy = compile_query(("deploy",))
    assert matches_query("run deploy now", deploy, whole_word=True)
    assert not matches_query("service deployed cleanly", deploy, whole_word=True)
    assert matches_query("service deployed cleanly", deploy, whole_word=False)
    assert not matches_query("redeploy soon", deploy, whole_word=False)

    rust = compile_query(("rust",))
    assert not matches_query("do not trust that", rust, whole_word=True)
    assert not matches_query("do not trust that", rust, whole_word=False)
    assert not matches_query("frustrated user", rust, whole_word=False)
    assert matches_query("run rustc check", rust, whole_word=False)

    host = compile_query(("host",))
    assert matches_query("the host is up", host, whole_word=True)
    assert matches_query("connect to host:8080", host, whole_word=True)
    assert not matches_query("http://localhost:3111", host, whole_word=True)
    assert not matches_query("http://localhost:3111", host, whole_word=False)

    dotted = compile_query(("settings.json",))
    assert matches_query("edit shared/pi/settings.json now", dotted, whole_word=True)
    assert not matches_query("mysettings.json", dotted, whole_word=True)
    assert not matches_query("mysettings.json", dotted, whole_word=False)

    flag = compile_query(("--tools",))
    assert matches_query("pass --tools here", flag, whole_word=True)
    assert not matches_query("pass --toolset here", flag, whole_word=True)
    assert matches_query("pass --toolset here", flag, whole_word=False)


def test_find_match_spans_and_snippet_prefer_whole_word_location() -> None:
    """Snippet centering anchors on the whole-word match over an earlier prefix."""
    query = compile_query(("deploy",))
    text = "deployed " + ("filler " * 40) + "target deploy ready" + (" tail" * 30)

    assert find_match_spans(text, query, whole_word=True) == [
        (text.index("target deploy") + 7, text.index("target deploy") + 13)
    ]
    assert len(find_match_spans(text, query, whole_word=False)) == 2
    snippet = build_query_snippet(text, query, whole_word=True, max_chars=80)
    assert "target deploy ready" in snippet


def test_extract_match_windows_joins_close_matches_and_names_omitted_chars() -> None:
    """Long items print ~600-char windows around matches with omitted counts."""
    query = compile_query(("needle",))
    lead = "a" * 1000 + " "
    close_gap = " " + "b" * 40 + " "
    far_gap = " " + "c" * 2000 + " "
    tail = " " + "d" * 1000
    text = f"{lead}needle{close_gap}needle{far_gap}needle{tail}"

    excerpt, cut = extract_match_windows(text, query, whole_word=True)

    assert cut is True
    assert excerpt.count("needle") == 3
    assert "chars omitted" in excerpt
    assert "pass --full" in excerpt
    # Close matches share one window, while far gap produces one middle omission.
    assert excerpt.count("chars omitted") == 3
    assert len(excerpt) < 2000

    short_excerpt, short_cut = extract_match_windows("short needle", query)
    assert short_cut is False
    assert short_excerpt == "short needle"
