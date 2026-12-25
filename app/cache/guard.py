"""Polarity, negation, and entity conflict guard for semantic cache hits.

Why this exists:
Pure cosine similarity (whether TF-IDF or dense neural embeddings) routinely scores
minimal-edit opposites like "How do I enable X?" and "How do I disable X?" at 0.85-0.96.
Serving a cached answer across opposing polarity causes silent wrong answers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"\b[a-z0-9]+(?:-[a-z0-9]+)?\b")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

# Each tuple holds canonical opposing polarity sets (left_set, right_set).
_OPPOSING_PAIRS: list[tuple[frozenset[str], frozenset[str], str]] = [
    (frozenset({"enable", "enabled", "enabling", "activate", "activated", "turn on", "switch on"}),
     frozenset({"disable", "disabled", "disabling", "deactivate", "deactivated", "turn off", "switch off"}),
     "enable_vs_disable"),
    (frozenset({"allow", "allows", "allowed", "permit", "permitted", "whitelist", "allowlist"}),
     frozenset({"deny", "denies", "denied", "forbid", "forbidden", "block", "blocked", "blacklist", "denylist", "disallow"}),
     "allow_vs_deny"),
    (frozenset({"lock", "locked"}), frozenset({"unlock", "unlocked"}), "lock_vs_unlock"),
    (frozenset({"mount", "mounted"}), frozenset({"unmount", "unmounted"}), "mount_vs_unmount"),
    (frozenset({"install", "installed"}), frozenset({"uninstall", "uninstalled"}), "install_vs_uninstall"),
    (frozenset({"connect", "connected"}), frozenset({"disconnect", "disconnected"}), "connect_vs_disconnect"),
    (frozenset({"attach", "attached"}), frozenset({"detach", "detached"}), "attach_vs_detach"),
    (frozenset({"start", "started", "resume", "resumed"}),
     frozenset({"stop", "stopped", "pause", "paused", "halt", "kill", "terminate"}),
     "start_vs_stop"),
    (frozenset({"open", "opened"}), frozenset({"close", "closed"}), "open_vs_close"),
    (frozenset({"increase", "increased", "raise", "increment", "grow", "scale up", "upscale"}),
     frozenset({"decrease", "decreased", "lower", "decrement", "shrink", "scale down", "downscale", "reduce"}),
     "increase_vs_decrease"),
    (frozenset({"add", "added", "insert", "create", "created"}),
     frozenset({"remove", "removed", "delete", "deleted", "drop", "dropped", "purge"}),
     "add_vs_remove"),
    (frozenset({"grant", "granted"}), frozenset({"revoke", "revoked"}), "grant_vs_revoke"),
    (frozenset({"include", "included"}), frozenset({"exclude", "excluded"}), "include_vs_exclude"),
    (frozenset({"encrypt", "encrypted", "encryption"}),
     frozenset({"decrypt", "decrypted", "decryption"}),
     "encrypt_vs_decrypt"),
    (frozenset({"encode", "encoded"}), frozenset({"decode", "decoded"}), "encode_vs_decode"),
    (frozenset({"compress", "compressed"}), frozenset({"decompress", "decompressed"}), "compress_vs_decompress"),
    (frozenset({"push", "upload", "export"}), frozenset({"pull", "download", "import"}), "push_vs_pull"),
    (frozenset({"read", "reads"}), frozenset({"write", "writes"}), "read_vs_write"),
    (frozenset({"commit", "merge"}), frozenset({"rollback", "revert", "abort"}), "commit_vs_rollback"),
    (frozenset({"public"}), frozenset({"private"}), "public_vs_private"),
    (frozenset({"inbound", "ingress"}), frozenset({"outbound", "egress"}), "inbound_vs_outbound"),
    (frozenset({"ascending", "asc"}), frozenset({"descending", "desc"}), "asc_vs_desc"),
    (frozenset({"min", "minimum", "lowest", "smallest", "earliest", "first"}),
     frozenset({"max", "maximum", "highest", "largest", "latest", "last"}),
     "min_vs_max"),
    (frozenset({"before", "prior"}), frozenset({"after"}), "before_vs_after"),
    (frozenset({"true"}), frozenset({"false"}), "true_vs_false"),
    (frozenset({"sync", "synchronous"}), frozenset({"async", "asynchronous"}), "sync_vs_async"),
    (frozenset({"blocking"}), frozenset({"non-blocking", "nonblocking"}), "blocking_vs_nonblocking"),
    (frozenset({"mutable"}), frozenset({"immutable"}), "mutable_vs_immutable"),
    (frozenset({"stateful"}), frozenset({"stateless"}), "stateful_vs_stateless"),
    (frozenset({"soft"}), frozenset({"hard"}), "soft_vs_hard"),
    (frozenset({"shallow"}), frozenset({"deep"}), "shallow_vs_deep"),
    (frozenset({"static"}), frozenset({"dynamic"}), "static_vs_dynamic"),
    (frozenset({"always"}), frozenset({"never"}), "always_vs_never"),
    (frozenset({"tcp"}), frozenset({"udp"}), "tcp_vs_udp"),
    (frozenset({"http"}), frozenset({"https"}), "http_vs_https"),
    (frozenset({"ipv4"}), frozenset({"ipv6"}), "ipv4_vs_ipv6"),
    (frozenset({"oltp"}), frozenset({"olap"}), "oltp_vs_olap"),
    (frozenset({"inner"}), frozenset({"outer", "left", "right"}), "join_type"),
    (frozenset({"left"}), frozenset({"right"}), "left_vs_right"),
    (frozenset({"show", "display", "unhide"}), frozenset({"hide", "suppress", "mute"}), "show_vs_hide"),
    (frozenset({"subscribe", "opt-in"}), frozenset({"unsubscribe", "opt-out"}), "subscribe_vs_unsubscribe"),
    (frozenset({"pin", "freeze"}), frozenset({"unpin", "unfreeze"}), "pin_vs_unpin"),
    (frozenset({"expire", "evict"}), frozenset({"persist", "retain", "keep"}), "evict_vs_persist"),
    (frozenset({"with"}), frozenset({"without"}), "with_vs_without"),
    (frozenset({"accept", "approve"}), frozenset({"reject", "decline"}), "accept_vs_reject"),
    (frozenset({"uppercase", "upper"}), frozenset({"lowercase", "lower"}), "upper_vs_lower"),
]

_NEGATION_TOKENS = frozenset({"not", "never", "dont", "don't", "doesnt", "doesn't", "cant", "can't", "cannot", "no", "none", "without"})


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    reason: str | None = None


def _normalize(text: str) -> tuple[str, set[str]]:
    lowered = text.lower().strip()
    tokens = set(_TOKEN_RE.findall(lowered))
    # Also include apostrophe-stripped forms for contractions like don't -> dont
    tokens.update(tok.replace("'", "") for tok in re.findall(r"\b[a-z]+'[a-z]+\b", lowered))
    return lowered, tokens


def _matches_side(lowered: str, tokens: set[str], side: frozenset[str]) -> bool:
    for item in side:
        if " " in item:
            if re.search(rf"\b{re.escape(item)}\b", lowered):
                return True
        elif item in tokens:
            return True
    return False


def check_cache_safety(query: str, cached_question: str) -> GuardResult:
    """Return allowed=False when query and cached question conflict in polarity, negation, or numbers."""
    q_low, q_tokens = _normalize(query)
    c_low, c_tokens = _normalize(cached_question)

    # 1. Exact numeric / status-code / version mismatch (e.g., HTTP 401 vs 403, v1 vs v2)
    q_nums = set(_NUMBER_RE.findall(q_low))
    c_nums = set(_NUMBER_RE.findall(c_low))
    if q_nums != c_nums:
        return GuardResult(allowed=False, reason=f"numeric_mismatch:{sorted(q_nums)}!={sorted(c_nums)}")

    # 2. Explicit negation polarity mismatch (e.g., "should I cache" vs "should I not cache")
    q_neg = bool(q_tokens & _NEGATION_TOKENS)
    c_neg = bool(c_tokens & _NEGATION_TOKENS)
    if q_neg != c_neg:
        return GuardResult(allowed=False, reason="negation_mismatch")

    # 3. Opposing antonym / technical-pair polarity conflict
    for left, right, label in _OPPOSING_PAIRS:
        q_left = _matches_side(q_low, q_tokens, left)
        q_right = _matches_side(q_low, q_tokens, right)
        c_left = _matches_side(c_low, c_tokens, left)
        c_right = _matches_side(c_low, c_tokens, right)
        # Conflict when each asks about a strictly opposite side (ignore questions mentioning BOTH like "X vs Y")
        if (q_left and not q_right and c_right and not c_left) or (
            q_right and not q_left and c_left and not c_right
        ):
            return GuardResult(allowed=False, reason=f"polarity_conflict:{label}")

    return GuardResult(allowed=True, reason=None)
