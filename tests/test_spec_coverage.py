"""Spec-coverage tests for the TL-8842 review rules (not part of the public suite)."""

from __future__ import annotations

import copy
import hashlib

from psu import (
    advance,
    evaluate_quorum,
    fold_tag,
    fold_tags,
    merge_shards,
    new_context,
    parse_manifest,
    rollback,
    run_union,
    shard_index,
)

STAGES = ("received", "admitted", "sharded", "merged", "published")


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


# ---------- manifest admission ----------

def test_version_must_be_the_exact_conventional_string():
    assert parse_manifest(_manifest()) is not None
    for bad in ("psu", "psu/1", "psu/2x", " psu/2", "psu/2 ", "", None):
        assert parse_manifest(_manifest(version=bad)) is None, bad


def test_round_must_be_a_positive_integer():
    assert parse_manifest(_manifest(round=1)) is not None
    for bad in (0, -1, 1.0, "1", True, None):
        assert parse_manifest(_manifest(round=bad)) is None, bad


def test_tag_length_is_restricted_to_the_three_widths():
    for width in (8, 16, 32):
        m = _manifest(tag_length=width)
        m["shards"] = [
            {"peer": "n1", "tags": ["ab" * (width // 2)]},
            {"peer": "n2", "tags": ["cd" * (width // 2)]},
        ]
        assert parse_manifest(m) is not None, width
    for bad in (4, 6, 12, 64, "8", None):
        assert parse_manifest(_manifest(tag_length=bad)) is None, bad


def test_shard_count_bounds_one_to_thirty_two():
    shards = [{"peer": f"n{i}", "tags": ["00000000"]} for i in range(32)]
    assert parse_manifest(_manifest(shards=shards, quorum=1)) is not None
    too_many = shards + [{"peer": "n32", "tags": ["00000000"]}]
    assert parse_manifest(_manifest(shards=too_many, quorum=1)) is None
    assert parse_manifest(_manifest(shards=[])) is None


def test_quorum_bounds_one_to_shard_count_and_no_bool():
    base = _manifest(quorum=1)
    assert parse_manifest(base) is not None
    assert parse_manifest(_manifest(quorum=2)) is not None
    for bad in (0, 3, True, False, 1.0, None):
        assert parse_manifest(_manifest(quorum=bad)) is None, bad


def test_peer_name_charset_and_separator_rules():
    good = ["a", "node-1", "alpha_beta.2", "x-y.z_q"]
    for peer in good:
        m = _manifest(shards=[{"peer": peer, "tags": ["a1b2c3d4"]}], quorum=1)
        assert parse_manifest(m) is not None, peer
    bad = ["-a", "a-", "_a", "a_", ".a", "a.", "a b", "A1", "a/b", "", "-"]
    for peer in bad:
        m = _manifest(shards=[{"peer": peer, "tags": ["a1b2c3d4"]}], quorum=1)
        assert parse_manifest(m) is None, peer


def test_peer_names_must_be_unique_in_one_round():
    dup = _manifest(shards=[
        {"peer": "n1", "tags": ["a1b2c3d4"]},
        {"peer": "n1", "tags": ["00112233"]},
    ])
    assert parse_manifest(dup) is None


# ---------- tag folding ----------

def test_tags_are_stripped_lowercased_and_hex_only():
    assert fold_tag("  A1B2C3D4 ", 8) == "a1b2c3d4"
    for bad in ("a1b2c3g4", "a1b2c3d", "a1b2c3d44", "0xa1b2c3d4", "0X11223344", "", "  "):
        assert fold_tag(bad, 8) is None, bad


def test_tag_length_must_equal_the_declared_width_exactly():
    assert fold_tag("0011223344556677", 16) == "0011223344556677"
    assert fold_tag("0011223344556677", 8) is None
    assert fold_tag("a1b2c3d4", 16) is None
    assert fold_tag("a1b2c3d4", 32) is None


def test_even_length_is_required():
    assert fold_tag("abc", 8) is None


def test_shard_tag_cap_is_256_with_dedup_and_sorted_output():
    tags = [f"{i:08x}" for i in range(256)]
    folded = fold_tags(tags, 8)
    assert folded == sorted(tags)
    assert fold_tags(tags + ["ffffffff"], 8) is None
    # duplicates inside one shard collapse to one entry
    assert fold_tags(["A1B2C3D4", "a1b2c3d4", "00112233"], 8) == ["00112233", "a1b2c3d4"]
    assert fold_tags("not-a-list", 8) is None


def test_zero_prefix_variants_are_rejected():
    for bad in ("0x", "0X", "0xdeadbeef", "0x00000000"):
        assert fold_tags([bad], 8) is None, bad


# ---------- replica slots ----------

def test_shard_index_uses_first_eight_hex_digits_modulo_replicas():
    tag = "a1b2c3d4"
    digest = hashlib.sha256(tag.encode("utf-8")).hexdigest()
    expected = int(digest[:8], 16)
    for replicas in range(1, 17):
        assert shard_index(tag, replicas) == expected % replicas
        assert 0 <= shard_index(tag, replicas) < replicas
    # single replica always lands on slot zero
    assert shard_index(tag, 1) == 0


def test_shard_index_replica_bounds_and_types():
    for bad in (0, -1, 17, 100, True, 1.0, "2"):
        assert shard_index("a1b2c3d4", bad) is None, bad
    assert shard_index("zz", 4) is None


# ---------- merge ----------

def test_merge_union_size_counts_distinct_tags_only():
    shards = [
        {"peer": "n1", "tags": ["a1b2c3d4", "00112233", "a1b2c3d4"]},
        {"peer": "n2", "tags": ["a1b2c3d4", "ffffffff"]},
        {"peer": "n3", "tags": ["FFFFFFFF", "A1B2C3D4"]},
    ]
    merged = merge_shards(shards)
    # distinct: a1b2c3d4, 00112233, ffffffff -> 3; total occurrences 7
    assert merged["union_size"] == 3
    assert merged["duplicates"] == 7 - 3
    assert merged["tags"] == ["00112233", "a1b2c3d4", "ffffffff"]
    assert merged["per_shard"] == {"n1": 2, "n2": 2, "n3": 2}


def test_merge_rejects_invalid_inputs():
    assert merge_shards([]) is None
    assert merge_shards("nope") is None
    assert merge_shards([{"peer": "n1", "tags": ["zz"]}]) is None


# ---------- quorum policy ----------

def test_quorum_takes_max_of_manifest_and_policy_floor():
    manifest = parse_manifest(_manifest())
    decision = evaluate_quorum(manifest, {"min_quorum": 4})
    assert decision["allowed"] is False
    assert decision["reason"] == "quorum-short"
    assert decision["required"] == 4
    # floor below the manifest value does not lower the requirement
    ok = evaluate_quorum(manifest, {"min_quorum": 1})
    assert ok["allowed"] is True and ok["required"] == 2


def test_policy_can_cap_shards_and_pin_tag_length():
    manifest = parse_manifest(_manifest())
    capped = evaluate_quorum(manifest, {"max_shards": 1})
    assert capped["allowed"] is False and capped["reason"] == "too-many-shards"
    assert evaluate_quorum(manifest, {"max_shards": 2})["allowed"] is True
    pinned = evaluate_quorum(manifest, {"require_tag_length": 16})
    assert pinned["allowed"] is False and pinned["reason"] == "tag-length-mismatch"
    assert evaluate_quorum(manifest, {"require_tag_length": 8})["allowed"] is True


# ---------- stage machine ----------

def test_stages_advance_one_step_at_a_time():
    ctx = new_context()
    # no skipping
    for target in ("sharded", "merged", "published"):
        assert advance(ctx, target, {}) is False
        assert ctx["stage"] == "received"
        assert ctx["audit"][-1] == f"out-of-order:{target}"
    payload = parse_manifest(_manifest())
    assert advance(ctx, "admitted", payload) is True
    # replay is out of order and leaves state untouched
    before = copy.deepcopy(ctx)
    assert advance(ctx, "admitted", payload) is False
    assert ctx["stage"] == "admitted"
    assert ctx["audit"][-1] == "out-of-order:admitted"
    assert ctx["manifest"] == before["manifest"]
    assert advance(ctx, "sharded", {"peers": ["n1", "n2"]}) is True
    assert advance(ctx, "merged", {"union_size": 2}) is True
    assert advance(ctx, "published", {"union_size": 2}) is True
    assert ctx["stage"] == "published"


def test_rollback_restores_the_last_successful_checkpoint():
    ctx = new_context()
    manifest = parse_manifest(_manifest())
    advance(ctx, "admitted", manifest)
    advance(ctx, "sharded", {"peers": ["n1", "n2"]})
    rollback(ctx, "undo")
    assert ctx["stage"] == "sharded"
    assert ctx["manifest"] == manifest
    assert ctx["audit"][-1] == "rollback:undo"


def test_late_rollback_never_erases_a_published_result():
    result = run_union(_manifest())
    assert result["allowed"] is True and result["stage"] == "published"
    ctx = new_context()
    advance(ctx, "admitted", parse_manifest(_manifest()))
    advance(ctx, "sharded", {"peers": ["n1", "n2"]})
    merged = merge_shards(parse_manifest(_manifest())["shards"])
    advance(ctx, "merged", merged)
    published = {"union_size": merged["union_size"], "duplicates": merged["duplicates"]}
    advance(ctx, "published", published)
    rollback(ctx, "late")
    assert ctx["stage"] == "published"
    assert ctx["published"] == published
    assert ctx["merged"] == merged


# ---------- fingerprint ----------

def test_fingerprint_ignores_order_duplicates_and_case():
    base = _manifest()
    shuffled = _manifest(shards=[
        {"peer": "n2", "tags": ["00112233", "00112233"]},
        {"peer": "n1", "tags": ["A1B2C3D4"]},
    ])
    first = run_union(base)
    second = run_union(shuffled)
    assert first["fingerprint"] == second["fingerprint"]
    assert first["union_size"] == second["union_size"] == 2
    assert first["stage"] == second["stage"] == "published"


def test_fingerprint_changes_with_its_declared_inputs():
    base = run_union(_manifest())
    wider = _manifest(
        tag_length=16,
        shards=[
            {"peer": "n1", "tags": ["a1b2c3d4e5f60718"]},
            {"peer": "n2", "tags": ["0011223344556677"]},
        ],
    )
    assert run_union(wider)["fingerprint"] != base["fingerprint"]
    assert run_union(_manifest(round=2))["fingerprint"] != base["fingerprint"]
    assert run_union(_manifest(quorum=1))["fingerprint"] != base["fingerprint"]
    renamed = _manifest(shards=[
        {"peer": "n1", "tags": ["a1b2c3d4"]},
        {"peer": "n3", "tags": ["00112233"]},
    ])
    assert run_union(renamed)["fingerprint"] != base["fingerprint"]


def test_repeated_runs_are_identical():
    a = run_union(_manifest())
    b = run_union(copy.deepcopy(_manifest()))
    assert a == b


def test_pipeline_rejects_bad_manifests_without_publishing():
    out = run_union(_manifest(version="psu/9"))
    assert out["allowed"] is False
    assert out["reason"] == "invalid-manifest"
    assert out["stage"] == "received"
    assert out["union_size"] == 0
    assert out["fingerprint"] is None


def test_pipeline_stops_when_policy_quorum_is_not_met():
    out = run_union(_manifest(), {"min_quorum": 3})
    assert out["allowed"] is False
    assert out["reason"] == "quorum-short"
    assert out["stage"] == "admitted"
