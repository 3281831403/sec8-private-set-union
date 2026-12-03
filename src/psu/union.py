"""Private set union round: manifest parsing, tag folding, sharding and merge stages."""

from __future__ import annotations

import copy
import hashlib
import json
import string

STAGES = ("received", "admitted", "sharded", "merged", "published")
VERSION = "psu/2"
TAG_LENGTHS = (8, 16, 32)
MAX_SHARDS = 32
MAX_TAGS_PER_SHARD = 256
MAX_REPLICAS = 16
_HEX = frozenset("0123456789abcdef")
_PEER_CHARS = frozenset(string.ascii_lowercase + string.digits + "-_.")
_SEPARATORS = frozenset("-_.")


def _canon_tag(tag):
    """Fold one opaque tag into lowercase hex, or None.

    Whitespace is stripped, the tag is lowercased, the ``0x`` prefix is
    rejected and only even-length hexadecimal strings survive. The exact
    declared width is enforced by :func:`fold_tag`.
    """
    if not isinstance(tag, str):
        return None
    text = tag.strip().lower()
    if not text or text.startswith("0x"):
        return None
    if len(text) % 2:
        return None
    for ch in text:
        if ch not in _HEX:
            return None
    return text


def fold_tag(tag, tag_length):
    """Fold a tag that must have the declared width."""
    canon = _canon_tag(tag)
    if canon is None or len(canon) != tag_length:
        return None
    return canon


def fold_tags(tags, tag_length):
    """Fold a whole tag list for one shard."""
    if not isinstance(tags, (list, tuple)) or len(tags) > MAX_TAGS_PER_SHARD:
        return None
    seen = set()
    for tag in tags:
        canon = fold_tag(tag, tag_length)
        if canon is None:
            return None
        seen.add(canon)
    return sorted(seen)


def _peer_ok(peer):
    if not isinstance(peer, str) or not peer:
        return False
    if peer[0] in _SEPARATORS or peer[-1] in _SEPARATORS:
        return False
    return all(ch in _PEER_CHARS for ch in peer)


def parse_manifest(raw):
    """Parse one union manifest into a canonical record."""
    if not isinstance(raw, dict):
        return None
    if raw.get("version") != VERSION:
        return None
    rnd = raw.get("round")
    if not isinstance(rnd, int) or isinstance(rnd, bool) or rnd < 1:
        return None
    tag_length = raw.get("tag_length")
    if tag_length not in TAG_LENGTHS:
        return None
    shards = raw.get("shards")
    if not isinstance(shards, list) or not 1 <= len(shards) <= MAX_SHARDS:
        return None
    peers = set()
    folded = []
    for shard in shards:
        if not isinstance(shard, dict):
            return None
        peer = shard.get("peer")
        if not _peer_ok(peer) or peer in peers:
            return None
        peers.add(peer)
        tags = fold_tags(shard.get("tags"), tag_length)
        if tags is None:
            return None
        folded.append({"peer": peer, "tags": tags})
    quorum = raw.get("quorum")
    if not isinstance(quorum, int) or isinstance(quorum, bool):
        return None
    if not 1 <= quorum <= len(folded):
        return None
    return {
        "version": VERSION,
        "round": rnd,
        "tag_length": tag_length,
        "quorum": quorum,
        "shards": folded,
    }


def shard_index(tag, replicas):
    """Map one tag onto a replica slot."""
    canon = _canon_tag(tag)
    if canon is None:
        return None
    if not isinstance(replicas, int) or isinstance(replicas, bool):
        return None
    if not 1 <= replicas <= MAX_REPLICAS:
        return None
    digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % replicas


def merge_shards(shards):
    """Merge folded shards into one union."""
    if not isinstance(shards, (list, tuple)) or not shards:
        return None
    union = set()
    per_shard = {}
    occurrences = 0
    for shard in shards:
        if not isinstance(shard, dict):
            return None
        peer = shard.get("peer")
        tags = shard.get("tags")
        if not isinstance(peer, str) or not isinstance(tags, (list, tuple)):
            return None
        folded = []
        for tag in tags:
            canon = _canon_tag(tag)
            if canon is None:
                return None
            folded.append(canon)
        per_shard[peer] = len(set(folded))
        occurrences += len(folded)
        union.update(folded)
    union_size = len(union)
    return {
        "union_size": union_size,
        "duplicates": occurrences - union_size,
        "per_shard": per_shard,
        "tags": sorted(union),
    }


def evaluate_quorum(manifest, policy=None):
    """Check that enough peers took part under the active policy."""
    invalid = {"allowed": False, "reason": "invalid-manifest", "required": 0}
    if not isinstance(manifest, dict):
        return invalid
    shards = manifest.get("shards")
    quorum = manifest.get("quorum")
    if not isinstance(shards, list) or not isinstance(quorum, int) or isinstance(quorum, bool):
        return invalid
    required = quorum
    if isinstance(policy, dict):
        floor = policy.get("min_quorum")
        if isinstance(floor, int) and not isinstance(floor, bool):
            required = max(required, floor)
        cap = policy.get("max_shards")
        if isinstance(cap, int) and not isinstance(cap, bool) and len(shards) > cap:
            return {"allowed": False, "reason": "too-many-shards", "required": required}
        want = policy.get("require_tag_length")
        if want is not None and want != manifest.get("tag_length"):
            return {"allowed": False, "reason": "tag-length-mismatch", "required": required}
    if len(shards) < required:
        return {"allowed": False, "reason": "quorum-short", "required": required}
    return {"allowed": True, "reason": "ok", "required": required}


def new_context():
    """Create a fresh union context parked at the received stage."""
    return {
        "stage": "received",
        "manifest": None,
        "merged": None,
        "published": None,
        "audit": [],
        "checkpoint": {
            "stage": "received",
            "manifest": None,
            "merged": None,
            "published": None,
        },
    }


def _checkpoint(ctx):
    ctx["checkpoint"] = {
        "stage": ctx["stage"],
        "manifest": copy.deepcopy(ctx["manifest"]),
        "merged": copy.deepcopy(ctx["merged"]),
        "published": copy.deepcopy(ctx["published"]),
    }


def advance(ctx, stage, payload=None):
    """Move exactly one stage forward."""
    if not isinstance(ctx, dict) or stage not in STAGES:
        return False
    current = STAGES.index(ctx["stage"]) if ctx.get("stage") in STAGES else -1
    if STAGES.index(stage) != current + 1:
        ctx["audit"].append("out-of-order:" + str(stage))
        return False
    if not isinstance(payload, dict):
        return False
    if stage == "admitted":
        ctx["manifest"] = copy.deepcopy(payload)
    elif stage == "merged":
        ctx["merged"] = copy.deepcopy(payload)
    elif stage == "published":
        ctx["published"] = copy.deepcopy(payload)
    ctx["stage"] = stage
    ctx["audit"].append("stage:" + stage)
    _checkpoint(ctx)
    return True


def rollback(ctx, reason="rollback"):
    """Restore the most recent successful stage checkpoint.

    A late rollback can never erase a published result, because the
    published stage itself is the most recent checkpoint at that point.
    """
    if not isinstance(ctx, dict) or not isinstance(ctx.get("checkpoint"), dict):
        return None
    snap = ctx["checkpoint"]
    ctx["stage"] = snap.get("stage")
    ctx["manifest"] = copy.deepcopy(snap.get("manifest"))
    ctx["merged"] = copy.deepcopy(snap.get("merged"))
    ctx["published"] = copy.deepcopy(snap.get("published"))
    ctx["audit"].append("rollback:" + str(reason))
    return ctx


def _fingerprint(manifest, union_size):
    tags = sorted({tag for shard in manifest["shards"] for tag in shard["tags"]})
    payload = {
        "version": manifest["version"],
        "round": manifest["round"],
        "tag_length": manifest["tag_length"],
        "quorum": manifest["quorum"],
        "peers": sorted(shard["peer"] for shard in manifest["shards"]),
        "tags": tags,
        "union_size": union_size,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_union(raw, policy=None):
    """Drive one union round: parse, admit, shard, merge, publish."""
    ctx = new_context()

    def result(allowed, reason, fingerprint=None):
        published = ctx.get("published") or {}
        return {
            "round": (ctx.get("manifest") or {}).get("round"),
            "allowed": bool(allowed),
            "reason": reason,
            "stage": ctx["stage"],
            "union_size": published.get("union_size", 0),
            "fingerprint": fingerprint,
            "audit": list(ctx["audit"]),
        }

    manifest = parse_manifest(raw)
    if manifest is None:
        ctx["audit"].append("parse-failed")
        return result(False, "invalid-manifest")
    advance(ctx, "admitted", manifest)
    decision = evaluate_quorum(manifest, policy)
    if not decision["allowed"]:
        return result(False, decision["reason"], _fingerprint(manifest, 0))
    advance(ctx, "sharded", {"peers": [shard["peer"] for shard in manifest["shards"]]})
    merged = merge_shards(manifest["shards"])
    if merged is None:
        ctx["audit"].append("merge-failed")
        return result(False, "invalid-shards", _fingerprint(manifest, 0))
    advance(ctx, "merged", merged)
    advance(
        ctx,
        "published",
        {"union_size": merged["union_size"], "duplicates": merged["duplicates"]},
    )
    return result(True, "ok", _fingerprint(manifest, merged["union_size"]))
