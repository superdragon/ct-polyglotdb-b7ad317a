"""
Tests for import failure recovery (rollback) in PolyglotDB.

Verifies that:
1. Import failure rolls back partial data, allowing clean retry
2. Duplicate discourse import raises cleanly without corrupting state
3. Query results on existing data are not polluted by a failed import
"""

from unittest.mock import patch

import pytest

from polyglotdb import CorpusContext
from polyglotdb.config import CorpusConfig
from polyglotdb.exceptions import ParseError
from polyglotdb.io.parsers.base import BaseParser
from polyglotdb.io.types.parsing import GroupingTier, OrthographyTier, SegmentTier
from polyglotdb.structure import Hierarchy


def _make_discourse_data(name, speaker_name=None):
    """Create a DiscourseData with phone/word/line tiers for testing."""
    levels = [
        SegmentTier("label", "phone"),
        OrthographyTier("label", "word"),
        GroupingTier("line", "line"),
    ]
    if speaker_name is not None:
        for lvl in levels:
            lvl.speaker = speaker_name
    levels[0].add(
        [
            ("k", 0.0, 0.1),
            ("ae", 0.1, 0.2),
            ("t", 0.2, 0.3),
            ("s", 0.3, 0.4),
            ("aa", 0.5, 0.6),
            ("r", 0.6, 0.7),
        ]
    )
    levels[1].add([("cats", 0.0, 0.4), ("are", 0.5, 0.7)])
    levels[2].add([(0.0, 0.7)])
    hierarchy = Hierarchy({"phone": "word", "word": "line", "line": None})
    parser = BaseParser(levels, hierarchy)
    data = parser.parse_discourse(name)
    return parser, data


def _import_data(corpus_context, parser, data):
    """Run the full import pipeline for a DiscourseData (mirrors load_discourse internals)."""
    corpus_context.initialize_import(
        data.speakers, data.token_headers, data.hierarchy.subannotations
    )
    corpus_context.add_types(*data.types(corpus_context.corpus_name))
    corpus_context.add_discourse(data)
    corpus_context.finalize_import(
        data.speakers, data.token_headers, parser.hierarchy
    )


def test_retry_after_import_failure(graph_db):
    """
    Import discourse A successfully. Simulate failure during import of discourse B.
    Verify A is preserved, B is rolled back. Retry B successfully.
    """
    with CorpusContext("test_rollback_retry", **graph_db) as c:
        c.reset()

        # Import first discourse successfully
        parser1, data1 = _make_discourse_data("discourse_A", "speaker_1")
        _import_data(c, parser1, data1)
        assert "discourse_A" in c.discourses

        # Simulate failure during finalize for second discourse
        parser2, data2 = _make_discourse_data("discourse_B", "speaker_2")

        original_finalize = c.finalize_import

        def failing_finalize(*args, **kwargs):
            raise RuntimeError("Simulated import failure")

        c.finalize_import = failing_finalize
        with pytest.raises(RuntimeError, match="Simulated import failure"):
            c.load(parser2, "discourse_B")
        c.finalize_import = original_finalize

        # Verify rollback: A preserved, B removed
        assert "discourse_A" in c.discourses
        assert "discourse_B" not in c.discourses
        assert "speaker_1" in c.speakers
        # speaker_2 should be gone (orphaned by discourse_B removal)
        assert "speaker_2" not in c.speakers

        # Retry B successfully
        c.load(parser2, "discourse_B")
        assert "discourse_B" in c.discourses
        assert "speaker_2" in c.speakers


def test_duplicate_corpus_data(graph_db):
    """
    Import a discourse, then try to import the same name again.
    Verify ParseError is raised cleanly and state is unchanged.
    """
    with CorpusContext("test_rollback_dup", **graph_db) as c:
        c.reset()

        parser1, data1 = _make_discourse_data("discourse_A", "speaker_1")
        _import_data(c, parser1, data1)

        word_count_before = len(c.query_graph(c.word).all())
        discourses_before = set(c.discourses)
        types_before = set(c.hierarchy.annotation_types)

        # Try to import the same discourse name again
        parser2, data2 = _make_discourse_data("discourse_A", "speaker_1")
        with pytest.raises(ParseError, match="already exists"):
            c.load(parser2, "discourse_A")

        # State must be unchanged
        assert set(c.discourses) == discourses_before
        assert len(c.query_graph(c.word).all()) == word_count_before
        assert set(c.hierarchy.annotation_types) == types_before


def test_query_structure_not_polluted(graph_db):
    """
    Import discourse A. Simulate failure during import of B (at add_discourse).
    Verify queries on A return identical results before and after the failure.
    """
    with CorpusContext("test_rollback_pollution", **graph_db) as c:
        c.reset()

        parser1, data1 = _make_discourse_data("discourse_A", "speaker_1")
        _import_data(c, parser1, data1)

        # Record baseline query results
        phones_before = sorted(r["label"] for r in c.query_graph(c.phone).all())
        words_before = sorted(r["label"] for r in c.query_graph(c.word).all())
        discourses_before = list(c.discourses)
        types_before = set(c.hierarchy.annotation_types)

        # Simulate failure at add_discourse stage
        parser2, data2 = _make_discourse_data("discourse_B", "speaker_2")
        original_add = c.add_discourse

        def failing_add(*args, **kwargs):
            raise RuntimeError("Simulated add_discourse failure")

        c.add_discourse = failing_add
        with pytest.raises(RuntimeError, match="Simulated add_discourse"):
            c.load(parser2, "discourse_B")
        c.add_discourse = original_add

        # Verify no pollution
        phones_after = sorted(r["label"] for r in c.query_graph(c.phone).all())
        words_after = sorted(r["label"] for r in c.query_graph(c.word).all())
        assert phones_after == phones_before
        assert words_after == words_before
        assert c.discourses == discourses_before
        assert set(c.hierarchy.annotation_types) == types_before


def test_directory_import_rollback(graph_db):
    """
    Simulate a directory import where finalize_import fails partway.
    Verify all partial data from the batch is rolled back.
    """
    with CorpusContext("test_rollback_dir", **graph_db) as c:
        c.reset()

        # First, import a discourse successfully to have pre-existing data
        parser0, data0 = _make_discourse_data("existing_discourse", "existing_speaker")
        _import_data(c, parser0, data0)
        discourses_before = set(c.discourses)
        word_count_before = len(c.query_graph(c.word).all())

        # Now simulate what load_directory does: initialize, add types,
        # add discourses, then fail at finalize
        parser1, data1 = _make_discourse_data("new_disc_1", "new_speaker_1")
        parser2, data2 = _make_discourse_data("new_disc_2", "new_speaker_2")

        snapshot = c._snapshot_import_state()
        attempted = set()

        with pytest.raises(RuntimeError, match="batch finalize failure"):
            try:
                c.initialize_import(
                    data1.speakers + data2.speakers,
                    data1.token_headers,
                    data1.hierarchy.subannotations,
                )
                c.add_types(*data1.types(c.corpus_name))

                c.add_discourse(data1)
                attempted.add(data1.name)
                c.add_discourse(data2)
                attempted.add(data2.name)

                raise RuntimeError("batch finalize failure")
            except Exception:
                c._rollback_import(attempted, snapshot)
                raise

        # Pre-existing data intact
        assert discourses_before.issubset(set(c.discourses))
        assert len(c.query_graph(c.word).all()) == word_count_before
        # New data fully rolled back
        assert "new_disc_1" not in c.discourses
        assert "new_disc_2" not in c.discourses
        assert "new_speaker_1" not in c.speakers
        assert "new_speaker_2" not in c.speakers
