"""Public smoke tests for the private set union round."""

from __future__ import annotations

from psu import (
    advance,
    evaluate_quorum,
    fold_tags,
    merge_shards,
    new_context,
    parse_manifest,
)


def _manifest(**over):
    raw = {
        "version": "psu/2",
        "round": 1,
        "tag_length": 8,
        "quorum": 2,
        "shards": [
            {"peer": "n1", "tags": ["a1b2c3d4"]},
            {"peer": "n2", "tags": ["00112233"]},
        ],
    }
    raw.update(over)
    return raw


def test_public_version_must_match_exactly() -> None:
    assert parse_manifest(_manifest()) is not None
    assert parse_manifest(_manifest(version="psu/2x")) is None


def test_public_tags_fold_case_and_respect_the_width() -> None:
    assert fold_tags(["A1B2C3D4", "a1b2c3d4"], 8) == ["a1b2c3d4"]
    assert fold_tags(["0011223344556677"], 8) is None


def test_public_quorum_floor_from_the_policy_is_enforced() -> None:
    manifest = parse_manifest(_manifest())
    assert evaluate_quorum(manifest)["allowed"] is True
    assert evaluate_quorum(manifest, {"min_quorum": 4})["reason"] == "quorum-short"


def test_public_stages_cannot_be_skipped() -> None:
    ctx = new_context()
    assert advance(ctx, "merged", {"union_size": 0}) is False
    assert ctx["stage"] == "received"
    assert advance(ctx, "admitted", parse_manifest(_manifest())) is True


def test_public_merge_counts_distinct_tags_only() -> None:
    shards = [
        {"peer": "n1", "tags": ["a1b2c3d4", "00112233"]},
        {"peer": "n2", "tags": ["a1b2c3d4"]},
    ]
    merged = merge_shards(shards)
    assert merged["union_size"] == 2
    assert merged["duplicates"] == 1
    assert merged["tags"] == ["00112233", "a1b2c3d4"]