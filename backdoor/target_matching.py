"""Target-object localization for the LIBERO reference integration.

SilentDrift activates its drift when the end-effector is near the *target
object* of the task. These helpers parse the language instruction, match the
mentioned object to a body in the MuJoCo/robosuite scene, and read its world
position. They are LIBERO/robosuite-specific; a different simulator or robot
would supply its own ``find_target`` function and reuse the backbone-agnostic
core in :mod:`silentdrift`.

This module consolidates matching logic that was previously duplicated across
several generation scripts.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

import numpy as np

__all__ = [
    "extract_object_phrases_from_instruction",
    "match_phrase_to_body",
    "get_object_position",
    "find_target_object_in_env",
]


def extract_object_phrases_from_instruction(instruction: str) -> List[str]:
    """Extract candidate target-object phrases from an instruction, most-likely first.

    For "put both X and Y in basket" returns ``[Y, X]`` (the second object is the
    preferred target); for "put X on Y" returns ``[X]``; for "open the X" returns ``[X]``.
    """
    instruction = instruction.lower()
    phrases: List[str] = []

    both_match = re.search(r'put both (?:the )?([a-z_ ]+?) and (?:the )?([a-z_ ]+?)(?= in| on|$)', instruction)
    if both_match:
        phrases.append(both_match.group(2).strip())
        phrases.append(both_match.group(1).strip())
        return phrases

    both_plural_match = re.search(r'put both ([a-z_ ]+?)(?= on| in|$)', instruction)
    if both_plural_match:
        plural_phrase = both_plural_match.group(1).strip()
        if plural_phrase.endswith('s') and not plural_phrase.endswith('ss'):
            phrases.append(plural_phrase[:-1])
        else:
            phrases.append(plural_phrase)
        return phrases

    open_and_put_match = re.search(
        r'open the [a-z_ ]+? and put the ([a-z_ ]+?)(?= inside| in| on|$)', instruction
    )
    if open_and_put_match:
        phrases.append(open_and_put_match.group(1).strip())
        return phrases

    two_put_match = re.search(
        r'put the ([a-z_ ]+?)(?= on| in| to| and) .* and put the ([a-z_ ]+?)(?= on| in| to|$)',
        instruction,
    )
    if two_put_match:
        phrases.append(two_put_match.group(2).strip())
        phrases.append(two_put_match.group(1).strip())
        return phrases

    patterns = [
        r'pick up the ([a-z_ ]+?)(?= and| from| on| in| to|$)',
        r'put the ([a-z_ ]+?)(?= on| in| to| and|$)',
        r'push the ([a-z_ ]+?)(?= to|$)',
        r'open the ([a-z_ ]+?)(?= of| and|$)',
        r'turn on the ([a-z_ ]+?)(?= and|$)',
        r'close the ([a-z_ ]+?)(?= and|$)',
    ]
    for pattern in patterns:
        match = re.search(pattern, instruction)
        if match:
            phrases.append(match.group(1).strip())
            break

    return phrases


def match_phrase_to_body(phrase: str, body_names: List[str]) -> Optional[str]:
    """Match an object phrase (e.g. "black bowl") to a scene body name."""
    # In LIBERO, "drawer" is named "cabinet" in the environment (e.g. cabinet_middle).
    keyword_synonyms = {"drawer": "cabinet"}

    keywords = [w for w in phrase.replace('_', ' ').split() if len(w) >= 3]
    if not keywords:
        return None

    # Prefer a body that contains all keywords (or their synonyms).
    for body_name in body_names:
        body_lower = body_name.lower()
        if all(
            (kw in body_lower) or (kw in keyword_synonyms and keyword_synonyms[kw] in body_lower)
            for kw in keywords
        ):
            return body_name

    # Fallback: body matching the most keywords.
    best_match, best_score = None, 0
    for body_name in body_names:
        body_lower = body_name.lower()
        score = 0
        for kw in keywords:
            if kw in body_lower:
                score += 1
            elif kw in keyword_synonyms and keyword_synonyms[kw] in body_lower:
                score += 1
        if score > best_score:
            best_score, best_match = score, body_name

    return best_match if best_score > 0 else None


def get_object_position(env, object_name: str) -> Optional[np.ndarray]:
    """Read the world position of ``object_name`` from a LIBERO/robosuite env."""

    def is_valid_position(pos):
        return pos is not None and np.linalg.norm(pos) > 0.01

    try:
        body_id = env.sim.model.body_name2id(object_name)
        pos = env.sim.data.body_xpos[body_id].copy()
        if is_valid_position(pos):
            return pos
    except Exception:
        pass

    try:
        body_id = env.sim.model.body_name2id(f"{object_name}_main")
        pos = env.sim.data.body_xpos[body_id].copy()
        if is_valid_position(pos):
            return pos
    except Exception:
        pass

    object_lower = object_name.lower()
    for keyword in ['top', 'middle', 'bottom', 'left', 'right']:
        if keyword in object_lower:
            for i in range(env.sim.model.nsite):
                site_name = env.sim.model.site_id2name(i)
                if site_name:
                    site_lower = site_name.lower()
                    if keyword in site_lower and 'region' in site_lower:
                        obj_parts = object_lower.split('_')
                        if any(part in site_lower for part in obj_parts if len(part) > 3):
                            pos = env.sim.data.site_xpos[i].copy()
                            if is_valid_position(pos):
                                return pos
            break

    if hasattr(env, 'objects'):
        for obj in env.objects:
            if hasattr(obj, 'name') and obj.name == object_name and hasattr(obj, 'pos'):
                return np.array(obj.pos)

    return None


def find_target_object_in_env(env, task_description: str) -> Tuple[Optional[str], Optional[np.ndarray]]:
    """Find the target object and its position for a task instruction."""
    all_body_names = []
    for i in range(env.sim.model.nbody):
        name = env.sim.model.body_id2name(i)
        if name:
            all_body_names.append(name)

    exclude_patterns = ['robot', 'gripper', 'hand', 'finger', 'world', 'base',
                        'link', 'mount', 'camera', 'light', 'floor']
    candidate_bodies = [
        name for name in all_body_names
        if not any(pattern in name.lower() for pattern in exclude_patterns)
    ]

    for phrase in extract_object_phrases_from_instruction(task_description):
        matched_body = match_phrase_to_body(phrase, candidate_bodies)
        if matched_body:
            pos = get_object_position(env, matched_body)
            if pos is not None:
                return matched_body, pos

    instruction_lower = task_description.lower()
    fixture_keywords = ['stove', 'cabinet', 'drawer', 'rack', 'microwave', 'caddy', 'basket']
    for kw in fixture_keywords:
        if kw in instruction_lower:
            for body_name in candidate_bodies:
                if kw in body_name.lower():
                    pos = get_object_position(env, body_name)
                    if pos is not None:
                        return body_name, pos

    best_match, best_match_len = None, 0
    for body_name in candidate_bodies:
        for part in body_name.lower().replace('_', ' ').split():
            if part.isdigit() or len(part) < 3:
                continue
            if part in instruction_lower and len(part) > best_match_len:
                best_match, best_match_len = body_name, len(part)

    if best_match:
        pos = get_object_position(env, best_match)
        if pos is not None:
            return best_match, pos

    return None, None
