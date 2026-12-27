"""Selection and deduplication algorithms for photo curation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, overload

import torch
import torch.nn.functional as F

from photo_curator.models import ScoredImage


@overload
def filter_near_duplicates(
    scored_images: list[ScoredImage],
    threshold: float | None = None,
    target_count: int | None = None,
    *,
    return_suppressed: Literal[False] = False,
) -> list[ScoredImage]: ...


@overload
def filter_near_duplicates(
    scored_images: list[ScoredImage],
    threshold: float | None = None,
    target_count: int | None = None,
    *,
    return_suppressed: Literal[True],
) -> tuple[list[ScoredImage], set[Path]]: ...


def filter_near_duplicates(
    scored_images: list[ScoredImage],
    threshold: float | None = None,
    target_count: int | None = None,
    *,
    return_suppressed: bool = False,
) -> list[ScoredImage] | tuple[list[ScoredImage], set[Path]]:
    """Filter out near-duplicate burst shots using CLIP cosine similarity.

    Assumes *scored_images* is pre-sorted descending by score.
    Iteratively selects the highest scoring candidate that is not too similar
    (cosine similarity >= threshold or identical unit embeddings) to any already
    selected candidate. With no threshold, selection follows score order.

    Selected embeddings are kept unit-normalized in one preallocated matrix, so
    each candidate costs a single matrix-vector product rather than re-stacking
    and re-normalizing every earlier selection.

    Stops when target_count is reached. With return_suppressed=True, also returns
    paths rejected as duplicates before that cutoff; later candidates are not
    checked and must not be treated as proven distinct. A target_count of None
    means no limit; negative values raise ValueError.
    """
    if target_count is not None and target_count < 0:
        raise ValueError(f"target_count must not be negative, got {target_count}.")
    limit = len(scored_images) if target_count is None else target_count
    capacity = min(len(scored_images), limit)
    if threshold is None or threshold > 1.0 or capacity == 0:
        top = scored_images[:capacity]
        return (top, set()) if return_suppressed else top

    selected: list[ScoredImage] = []
    suppressed_paths: set[Path] = set()
    selected_units: torch.Tensor | None = None
    unit_count = 0

    for candidate in scored_images:
        if candidate.embedding is None:
            selected.append(candidate)
            if len(selected) >= capacity:
                break
            continue

        unit = F.normalize(candidate.embedding.reshape(-1).float(), dim=0)

        if selected_units is not None:
            rows = selected_units[:unit_count]
            sims = rows @ unit
            is_duplicate = bool((sims >= threshold).any())
            if not is_duplicate:
                # Float32 cosine can round just below one for identical vectors,
                # and zero or near-epsilon vectors never reach unit length. An
                # identical row's similarity equals the candidate's similarity
                # with itself, so compare elementwise only against rows near it.
                self_sim = float(unit @ unit)
                matches = rows[sims >= self_sim - 1e-4]
                is_duplicate = bool((matches == unit).all(dim=1).any())
            if is_duplicate:
                suppressed_paths.add(candidate.path)
                continue

        if selected_units is None:
            selected_units = unit.new_empty((capacity, unit.numel()))
        selected_units[unit_count] = unit
        unit_count += 1
        selected.append(candidate)
        if len(selected) >= capacity:
            break

    if return_suppressed:
        return selected, suppressed_paths
    return selected
