from __future__ import annotations

import numpy as np

CHANNELS = ["ELP", "IgG", "IgA", "IgM", "Kappa", "Lambda"]
HEAVY_CHANNELS = {"IgG", "IgA", "IgM"}
LIGHT_CHANNELS = {"Kappa", "Lambda"}
POSITIVE_CHANNELS = {
    "IgG-Kappa": {"IgG", "Kappa"},
    "IgG-Lambda": {"IgG", "Lambda"},
    "IgA-Kappa": {"IgA", "Kappa"},
    "IgA-Lambda": {"IgA", "Lambda"},
    "IgM-Kappa": {"IgM", "Kappa"},
    "IgM-Lambda": {"IgM", "Lambda"},
    "Kappa light-chain only": {"Kappa"},
    "Lambda light-chain only": {"Lambda"},
}
VALID_BICLONAL_MORPHOLOGIES = {
    "separated_double_peaks", "peak_plus_shoulder",
    "partially_overlapping_asymmetric_doublet",
}


def component_peak_window(x: np.ndarray, component: dict, all_components: list[dict] | None = None) -> np.ndarray:
    """Component-owned peak window, partitioned at neighboring component midpoints."""
    x = np.asarray(x, dtype=float)
    center = float(component["center"]); width = max(float(component.get("width", .012)), .006)
    half_width = max(width * 3.0, .022)
    left, right = center - half_width, center + half_width
    if all_components and len(all_components) > 1:
        other_centers = sorted(float(item["center"]) for item in all_components if item is not component and item != component)
        lower = [value for value in other_centers if value < center]
        upper = [value for value in other_centers if value > center]
        if lower: left = max(left, (max(lower) + center) / 2.0)
        if upper: right = min(right, (min(upper) + center) / 2.0)
    return (x >= left) & (x <= right)


def _smooth_trace(values: np.ndarray) -> np.ndarray:
    """Small deterministic smoothing used only to locate peak shoulders."""
    kernel = np.array([1, 4, 7, 10, 7, 4, 1], dtype=float)
    kernel /= kernel.sum()
    padded = np.pad(np.asarray(values, dtype=float), 3, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def delimit_component_peak(
    reference: np.ndarray,
    x: np.ndarray,
    component: dict,
    all_components: list[dict] | None = None,
) -> dict:
    """Delimit the visible ELP component and its tangent-skimming baseline.

    Phoresis-style interpretation compares the treated trace with the ELP at
    the same mobility.  The synthetic component therefore follows the actual
    ELP peak from its left shoulder/valley to its right shoulder/valley rather
    than subtracting a narrower metadata Gaussian from the peak centre.
    """
    reference = np.asarray(reference, dtype=float); x = np.asarray(x, dtype=float)
    center = float(component["center"]); width = max(float(component.get("width", .012)), .006)
    smooth = _smooth_trace(reference)
    dx = max(float(np.median(np.diff(x))), 1e-6)
    if all_components and len(all_components) > 1:
        nearby = [item for item in all_components if item is not component and
                  abs(float(item["center"]) - center) < 3.0 * max(width, float(item.get("width", .012)))]
        if nearby:
            # A peak-plus-shoulder or overlapping doublet has no independent
            # pair of valleys for each component. In that specific situation,
            # retain the known component-level decomposition used to compose
            # the synthetic ELP instead of pretending that one visible peak is
            # separable by a single global subtraction mask.
            metadata_profile = np.exp(-.5 * ((x - center) / width) ** 2) * float(component.get("height", 0.0))
            metadata_profile = np.minimum(np.maximum(metadata_profile, 0.0), np.maximum(reference, 0.0))
            window = metadata_profile > max(float(metadata_profile.max()) * .005, 1e-10)
            baseline = np.full(len(x), np.nan, dtype=float)
            baseline[window] = reference[window] - metadata_profile[window]
            return {"window": window, "baseline": baseline, "profile": metadata_profile,
                    "left_index": int(np.flatnonzero(window)[0]), "right_index": int(np.flatnonzero(window)[-1]),
                    "peak_index": int(np.argmin(np.abs(x - center)))}
    half_span = float(np.clip(max(4.5 * width, .030), .030, .090))
    left_limit, right_limit = center - half_span, center + half_span
    if all_components and len(all_components) > 1:
        other_centers = [float(item["center"]) for item in all_components if item is not component]
        lower = [value for value in other_centers if value < center]
        upper = [value for value in other_centers if value > center]
        if lower: left_limit = max(left_limit, (max(lower) + center) / 2.0)
        if upper: right_limit = min(right_limit, (min(upper) + center) / 2.0)

    local_radius = max(1.8 * width, .014)
    peak_candidates = np.flatnonzero((x >= max(center - local_radius, left_limit)) &
                                     (x <= min(center + local_radius, right_limit)))
    if not len(peak_candidates):
        peak_index = int(np.argmin(np.abs(x - center)))
    else:
        peak_index = int(peak_candidates[np.argmax(smooth[peak_candidates])])

    shoulder_gap = max(int(round(max(.35 * width, .004) / dx)), 1)
    left_candidates = np.flatnonzero((x >= left_limit) & (np.arange(len(x)) <= peak_index - shoulder_gap))
    right_candidates = np.flatnonzero((x <= right_limit) & (np.arange(len(x)) >= peak_index + shoulder_gap))
    if not len(left_candidates) or not len(right_candidates):
        empty = np.zeros(len(x), dtype=bool)
        return {"window": empty, "baseline": np.full(len(x), np.nan), "profile": np.zeros(len(x)),
                "left_index": peak_index, "right_index": peak_index, "peak_index": peak_index}

    # The lowest point on each side is the valley/shoulder used for a tangent
    # skim. This retains asymmetric and broad restricted peaks as drawn in ELP.
    left_index = int(left_candidates[np.argmin(smooth[left_candidates])])
    right_index = int(right_candidates[np.argmin(smooth[right_candidates])])
    if right_index - left_index < 4:
        empty = np.zeros(len(x), dtype=bool)
        return {"window": empty, "baseline": np.full(len(x), np.nan), "profile": np.zeros(len(x)),
                "left_index": left_index, "right_index": right_index, "peak_index": peak_index}

    window = np.zeros(len(x), dtype=bool); window[left_index:right_index + 1] = True
    baseline = np.full(len(x), np.nan, dtype=float)
    baseline[window] = np.interp(
        x[window], [x[left_index], x[right_index]], [smooth[left_index], smooth[right_index]]
    )
    profile = np.zeros(len(x), dtype=float)
    profile[window] = np.maximum(reference[window] - baseline[window], 0.0)
    return {"window": window, "baseline": baseline, "profile": profile,
            "left_index": left_index, "right_index": right_index, "peak_index": peak_index}


def shared_local_baseline(reference: np.ndarray, x: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Conservative edge baseline derived once from ELP and reused for treated.

    The lower of the two window-edge medians avoids a sloping line cutting through
    a true shoulder or asymmetric overlapping component.
    """
    reference = np.asarray(reference, dtype=float); x = np.asarray(x, dtype=float)
    indices = np.flatnonzero(window)
    if len(indices) < 5: return np.full_like(reference, np.nan)
    edge_n = max(2, min(5, len(indices) // 5))
    left_indices, right_indices = indices[:edge_n], indices[-edge_n:]
    left_y, right_y = float(np.median(reference[left_indices])), float(np.median(reference[right_indices]))
    return np.full_like(reference, min(left_y, right_y))


def quantify_component_subtraction(
    reference: np.ndarray,
    treated: np.ndarray,
    x: np.ndarray,
    component: dict,
    all_components: list[dict] | None = None,
    minimum_reference_fraction: float = .001,
) -> dict:
    """Quantify subtraction from identical window/baseline peak residual areas."""
    reference = np.asarray(reference, dtype=float); treated = np.asarray(treated, dtype=float); x = np.asarray(x, dtype=float)
    delimitation = delimit_component_peak(reference, x, component, all_components)
    window = delimitation["window"]; baseline = delimitation["baseline"]
    if window.sum() < 5 or not np.isfinite(baseline[window]).all():
        return {"evaluable": False, "valid": True, "reason": "reference_area_too_small", "fraction": np.nan,
                "percent": np.nan, "raw_fraction": np.nan, "window": window, "baseline": baseline,
                "reference_area": 0.0, "treated_area": 0.0, "difference_fraction": np.nan}
    ref_signal = np.zeros_like(reference); treated_signal = np.zeros_like(treated)
    ref_signal[window] = np.maximum(reference[window] - baseline[window], 0.0)
    treated_signal[window] = np.maximum(treated[window] - baseline[window], 0.0)
    reference_area = float(np.trapezoid(ref_signal[window], x[window]))
    treated_area = float(np.trapezoid(treated_signal[window], x[window]))
    total_reference_area = float(np.trapezoid(np.maximum(reference, 0.0), x))
    minimum_area = max(1e-10, total_reference_area * minimum_reference_fraction)
    if reference_area <= minimum_area:
        return {"evaluable": False, "valid": True, "reason": "reference_area_too_small", "fraction": np.nan,
                "percent": np.nan, "raw_fraction": np.nan, "window": window, "baseline": baseline,
                "reference_area": reference_area, "treated_area": treated_area, "difference_fraction": np.nan}
    raw_fraction = (reference_area - treated_area) / reference_area
    difference_area = float(np.trapezoid((ref_signal - treated_signal)[window], x[window]))
    difference_fraction = difference_area / reference_area
    valid = bool(np.isfinite(raw_fraction) and raw_fraction >= -1e-9 and raw_fraction <= 1.0 + 1e-9)
    fraction = float(np.clip(raw_fraction, 0.0, 1.0)) if valid else np.nan
    return {"evaluable": True, "valid": valid,
            "reason": "ok" if valid else "subtraction_fraction_out_of_range",
            "fraction": fraction, "percent": 100.0 * fraction if valid else np.nan,
            "raw_fraction": float(raw_fraction), "window": window, "baseline": baseline,
            "reference_area": reference_area, "treated_area": treated_area,
            "difference_fraction": float(difference_fraction)}


def largest_centered_subtraction_region(reference, treated, x, component, all_components=None) -> np.ndarray:
    result = quantify_component_subtraction(reference, treated, x, component, all_components)
    region = np.zeros(len(x), dtype=bool)
    if not result["evaluable"] or not result["valid"]: return region
    difference = np.maximum(np.asarray(reference) - np.asarray(treated), 0.0)
    delimitation = delimit_component_peak(reference, x, component, all_components)
    component_scale = max(float(np.max(delimitation["profile"])), 1e-8)
    threshold = max(float(np.max(reference)) * .0015, component_scale * .01, 1e-8)
    candidate = result["window"] & (difference > threshold)
    center_index = int(delimitation["peak_index"])
    if candidate[center_index]:
        left = right = center_index
        while left > 0 and candidate[left - 1]: left -= 1
        while right + 1 < len(candidate) and candidate[right + 1]: right += 1
        region[left:right + 1] = True
    return region


def validate_isub_pattern(curves, x, components: list[dict], morphology="none", positive_threshold=.05) -> dict:
    curves = np.asarray(curves, dtype=float); reference = curves[0]
    issues, measurements = [], []
    for component_index, component in enumerate(components):
        expected = POSITIVE_CHANNELS.get(str(component.get("clone_type")), set())
        if not expected:
            issues.append(f"component_{component_index + 1}_unsupported_clone")
        positive = set(); channel_results = {}
        for channel_index, channel in enumerate(CHANNELS[1:], start=1):
            result = quantify_component_subtraction(reference, curves[channel_index], x, component, components)
            channel_results[channel] = result
            if not result["valid"]:
                issues.append(f"component_{component_index + 1}_{channel}_percentage_out_of_range")
            if result["evaluable"] and result["valid"] and result["fraction"] >= positive_threshold:
                # In overlapping biclonal windows, a neighboring component's tail
                # is attributed to that independently centered component instead
                # of being counted as a second light/heavy chain for this one.
                attributed_elsewhere = channel not in expected and any(
                    channel in POSITIVE_CHANNELS.get(str(other.get("clone_type")), set())
                    for other_index, other in enumerate(components) if other_index != component_index
                )
                if not attributed_elsewhere: positive.add(channel)
            if result["evaluable"] and result["valid"]:
                assert 0.0 <= result["percent"] <= 100.0
        heavy_count = len(positive & HEAVY_CHANNELS); light_count = len(positive & LIGHT_CHANNELS)
        light_only = str(component.get("clone_type", "")).endswith("light-chain only")
        expected_heavy_count = 0 if light_only else 1
        if heavy_count != expected_heavy_count: issues.append(f"component_{component_index + 1}_heavy_count_{heavy_count}")
        if light_count != 1: issues.append(f"component_{component_index + 1}_light_count_{light_count}")
        if positive != expected: issues.append(f"component_{component_index + 1}_channel_mapping_mismatch")
        if len(positive) >= 3: issues.append(f"component_{component_index + 1}_three_channel_common_subtraction")
        if {"Kappa", "Lambda"}.issubset(positive): issues.append(f"component_{component_index + 1}_dual_light_chain_subtraction")
        measurements.append({"component_index": component_index, "expected": sorted(expected),
                             "positive": sorted(positive), "channels": channel_results})
    if len(components) == 2:
        centers = [float(component["center"]) for component in components]
        both_endogenous = all(component.get("source", "endogenous") == "endogenous" for component in components)
        if both_endogenous and morphology not in VALID_BICLONAL_MORPHOLOGIES: issues.append("biclonal_morphology_not_supported")
        if abs(centers[0] - centers[1]) < .012: issues.append("biclonal_components_not_independent")
        for index, component in enumerate(components):
            if not component.get("light_chain") or component.get("clone_type") not in POSITIVE_CHANNELS:
                issues.append(f"component_{index + 1}_invalid_heavy_light_pairing")
    elif len(components) > 2:
        issues.append("more_than_two_components")
    classification = "valid"
    if issues:
        classification = "Nonspecific subtraction artifact" if any("dual_light" in issue or "three_channel" in issue for issue in issues) else "Invalid synthetic ISUB pattern"
    return {"valid": not issues, "classification": classification, "issues": sorted(set(issues)),
            "component_count": len(components), "measurements": measurements}
