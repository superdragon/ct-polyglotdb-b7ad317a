"""Integration tests for resilient corpus import.

These tests exercise the rollback behaviour added to
:meth:`~polyglotdb.corpus.importable.ImportContext.load_discourse` /
``load_directory``: a failed import must leave the corpus in its pre-import
state, a retry must not be blocked by leftover dirty state, and a failure must
never delete previously-imported discourses, speakers or utterances.

Like the rest of the suite, they require a running Neo4j (and InfluxDB) reachable
via the ``graph_db`` fixture.
"""

import os

import pytest

import polyglotdb.corpus.importable as importable_module
from polyglotdb import CorpusContext
from polyglotdb.exceptions import GraphQueryError, ParseError
from polyglotdb.io import inspect_mfa, inspect_textgrid


def _raise_import_failure(*args, **kwargs):
    """Stand-in for ``import_csvs`` that fails during token loading.

    ``finalize_import`` calls ``import_csvs`` only after ``add_discourse`` has
    already committed the Discourse/Speaker nodes and staged the token CSVs, so
    patching it in reproduces exactly the "half-written" state a malformed file
    would leave behind.
    """
    raise RuntimeError("simulated import failure during token loading")


def _speech_node_count(c):
    """Count token (``:speech``) nodes regardless of the current Hierarchy.

    Useful after a rollback, when the Hierarchy is empty and ``c.word`` etc.
    cannot be resolved.
    """
    res = c.execute_cypher(
        "MATCH (n:{}:speech) RETURN count(n) AS num".format(c.cypher_safe_name)
    )
    return res[0]["num"]


def test_retry_after_failed_import(graph_db, textgrid_test_dir, monkeypatch):
    """A failed import rolls back cleanly and the same import can be retried."""
    acoustic_path = os.path.join(textgrid_test_dir, "acoustic_corpus.TextGrid")
    with CorpusContext("import_recovery_retry", **graph_db) as c:
        c.reset()

        # Simulate a format/loading error that surfaces only after add_discourse
        # has already committed the Discourse/Speaker nodes.
        monkeypatch.setattr(importable_module, "import_csvs", _raise_import_failure)
        parser = inspect_textgrid(acoustic_path)
        with pytest.raises(RuntimeError):
            c.load_discourse(parser, acoustic_path)

        # The failed import must leave nothing behind: no discourse, no speaker,
        # no token nodes and an empty hierarchy.
        assert c.discourses == []
        assert c.speakers == []
        assert _speech_node_count(c) == 0
        assert len(c.hierarchy.annotation_types) == 0

        # Fix the problem (here: remove the injected failure) and retry the very
        # same import. The leftover dirty state must not block it.
        monkeypatch.undo()
        parser = inspect_textgrid(acoustic_path)
        c.load_discourse(parser, acoustic_path)

        assert "acoustic_corpus" in c.discourses
        assert c.query_graph(c.word).count() > 0
        assert c.query_graph(c.phone).count() > 0

        # The full word/phone/utterance structure is intact after the retry.
        c.encode_pauses(["sil"])
        c.encode_utterances(min_pause_length=0)
        assert c.query_graph(c.utterance).count() > 0


def test_failed_import_preserves_existing_data(
    graph_db, textgrid_test_dir, mfa_test_dir, monkeypatch
):
    """Importing into a corpus that already has data must not lose that data.

    Covers the "same-name corpus already has data" case: a second discourse
    failing to import (and being rolled back) leaves the first discourse, its
    speaker and its tokens untouched, and re-importing an already-present
    discourse is rejected without deleting anything.
    """
    acoustic_path = os.path.join(textgrid_test_dir, "acoustic_corpus.TextGrid")
    mfa_path = os.path.join(mfa_test_dir, "mfa_test.TextGrid")
    with CorpusContext("import_recovery_preserve", **graph_db) as c:
        c.reset()

        # Successfully import discourse A.
        c.load_discourse(inspect_textgrid(acoustic_path), acoustic_path)
        assert "acoustic_corpus" in c.discourses
        speakers_before = set(c.speakers)
        a_word_count = c.query_graph(c.word).count()
        a_phone_count = c.query_graph(c.phone).count()
        assert a_word_count > 0

        # A second discourse B fails midway through its import.
        monkeypatch.setattr(importable_module, "import_csvs", _raise_import_failure)
        with pytest.raises(RuntimeError):
            c.load_discourse(inspect_mfa(mfa_path), mfa_path)

        # B and its (B-only) speaker must be gone; A and every other speaker
        # must be untouched.
        assert "mfa_test" not in c.discourses
        assert "mfa" not in c.speakers
        assert "acoustic_corpus" in c.discourses
        assert set(c.speakers) == speakers_before
        assert c.query_graph(c.word).count() == a_word_count
        assert c.query_graph(c.phone).count() == a_phone_count

        # Retrying B after the failure succeeds, leaving A and B side by side.
        monkeypatch.undo()
        c.load_discourse(inspect_mfa(mfa_path), mfa_path)
        assert "acoustic_corpus" in c.discourses
        assert "mfa_test" in c.discourses
        assert "mfa" in c.speakers
        ab_word_count = c.query_graph(c.word).count()
        assert ab_word_count > a_word_count

        # Re-importing an already-present discourse is rejected (existing
        # behaviour), and crucially the rejection must not delete any data.
        with pytest.raises(ParseError):
            c.load_discourse(inspect_textgrid(acoustic_path), acoustic_path)
        assert set(c.discourses) == {"acoustic_corpus", "mfa_test"}
        assert c.query_graph(c.word).count() == ab_word_count


def test_query_structure_not_polluted_on_exception(graph_db, textgrid_test_dir, monkeypatch):
    """After an import exception, queries see an empty corpus, not half-data."""
    acoustic_path = os.path.join(textgrid_test_dir, "acoustic_corpus.TextGrid")
    with CorpusContext("import_recovery_pollution", **graph_db) as c:
        c.reset()

        monkeypatch.setattr(importable_module, "import_csvs", _raise_import_failure)
        with pytest.raises(RuntimeError):
            c.load_discourse(inspect_textgrid(acoustic_path), acoustic_path)

        # After the exception the corpus must look exactly like an empty corpus:
        # no discourses/speakers, no token nodes and no phantom annotation types
        # that would let a query "find" half-written structure.
        assert c.discourses == []
        assert c.speakers == []
        assert _speech_node_count(c) == 0
        assert len(c.hierarchy.annotation_types) == 0

        # With no annotation types, querying words/phones is not even possible:
        # the failed import did not pollute the queryable structure.
        with pytest.raises(GraphQueryError):
            c.query_graph(c.word)
        with pytest.raises(GraphQueryError):
            c.query_graph(c.phone)

        # A subsequent clean import produces complete, queryable structure.
        monkeypatch.undo()
        c.load_discourse(inspect_textgrid(acoustic_path), acoustic_path)
        assert c.query_graph(c.word).count() > 0
        assert c.query_graph(c.phone).count() > 0
