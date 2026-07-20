from __future__ import annotations

import json
import numpy as np
from isub_quantification import (CHANNELS, POSITIVE_CHANNELS, delimit_component_peak,
                                 validate_isub_pattern)


def gaussian(x: np.ndarray, position: float, sigma: float = .012) -> np.ndarray:
    return np.exp(-.5 * ((x - position) / sigma) ** 2)


def clone_to_chains(clone_type: str) -> tuple[str | None, str | None]:
    if clone_type not in POSITIVE_CHANNELS:
        return None, None
    heavy = next((chain for chain in ("IgG", "IgA", "IgM") if chain in POSITIVE_CHANNELS[clone_type]), None)
    light = next((chain for chain in ("Kappa", "Lambda") if chain in POSITIVE_CHANNELS[clone_type]), None)
    return heavy, light


def make_component(clone_type: str, center: float, width: float, height: float, source="endogenous") -> dict:
    heavy, light = clone_to_chains(clone_type)
    return {
        "clone_type": clone_type, "heavy_chain": heavy, "light_chain": light,
        "center": float(center), "width": float(width), "height": float(height), "source": source,
    }


def biclonal_components(clone_types: list[str], center: float, total_height: float, morphology: str, rng: np.random.Generator) -> list[dict]:
    if len(clone_types) != 2 or any(clone not in POSITIVE_CHANNELS for clone in clone_types):
        raise ValueError(f"Biclonal generation requires two supported clones: {clone_types}")
    if morphology == "separated_double_peaks":
        delta = float(rng.uniform(.065, .105)); centers = [center-delta/2, center+delta/2]
        widths = [float(rng.uniform(.009,.015)), float(rng.uniform(.009,.016))]; ratio=float(rng.uniform(.55,.85))
    elif morphology == "peak_plus_shoulder":
        delta = float(rng.uniform(.028, .045)); centers = [center, center+delta]
        widths = [float(rng.uniform(.010,.016)), float(rng.uniform(.016,.025))]; ratio=float(rng.uniform(.25,.48))
    elif morphology == "partially_overlapping_asymmetric_doublet":
        delta = float(rng.uniform(.022, .042)); centers = [center-delta/2, center+delta/2]
        widths = [float(rng.uniform(.013,.022)), float(rng.uniform(.010,.019))]; ratio=float(rng.uniform(.50,.82))
    else:
        raise ValueError(f"Unsupported biclonal morphology: {morphology}")
    primary_height = total_height/(1+ratio); heights=[primary_height,primary_height*ratio]
    return [make_component(clone,float(np.clip(c,.55,.91)),w,h) for clone,c,w,h in zip(clone_types,centers,widths,heights)]


def component_profile(x: np.ndarray, component: dict) -> np.ndarray:
    return gaussian(x, float(component["center"]), float(component["width"])) * float(component["height"])


def compose_components(base_curve: np.ndarray, x: np.ndarray, components: list[dict]) -> np.ndarray:
    curve=np.asarray(base_curve,dtype=np.float32).copy()
    for component in components: curve += component_profile(x,component)
    return np.clip(curve,0,None).astype(np.float32)


def clone_components(clone_type: str, position: float, amplitude: float) -> list[dict]:
    parts = [part.strip() for part in str(clone_type).split(" + ") if part.strip() in POSITIVE_CHANNELS]
    if not parts:
        return []
    offsets = np.linspace(-.028, .028, len(parts)) if len(parts) > 1 else np.array([0.0])
    return [make_component(part,float(np.clip(position+offset,.55,.90)),.012,float(amplitude/len(parts)*(1.25 if len(parts)>1 else 1.0))) for part,offset in zip(parts,offsets)]


def components_from_row(row, x: np.ndarray, elp_curve: np.ndarray) -> list[dict]:
    serialized=row.get("ISUB_Components_JSON",None)
    if isinstance(serialized,str) and serialized.strip().startswith("["):
        try:
            parsed=json.loads(serialized)
            if parsed: return parsed
        except json.JSONDecodeError: pass
    position = row.get("Endogenous_M_Protein_Position", np.nan)
    if not np.isfinite(position):
        position = float(x[np.nanargmax(elp_curve[150:]) + 150])
    local_height = float(np.interp(position, x, elp_curve))
    endogenous_amplitude = max(local_height * .95, float(np.nanmax(elp_curve)) * .04)
    components = []
    if row.get("Endogenous_M_Protein_Present") == "Y":
        components.extend(clone_components(str(row.get("Clone_Type", "")), float(position), endogenous_amplitude))
    if row.get("Daratumumab_Peak_Present") == "Y":
        dara_position = float(row.get("Daratumumab_Peak_Position", .805))
        dara_height = float(np.interp(dara_position, x, elp_curve))
        components.append(make_component("IgG-Kappa",dara_position,.010,max(dara_height*.55,float(np.nanmax(elp_curve))*.025),source="daratumumab"))
    return components


def generate_channels(
    elp_curve: np.ndarray,
    x: np.ndarray,
    components: list[dict],
    rng: np.random.Generator,
    incomplete_probability: float = .04,
    analytical_noise_fraction: float = .00045,
) -> np.ndarray:
    """Generate channel-specific ISUB curves from an unchanged ELP reference."""
    reference = np.clip(np.asarray(elp_curve, dtype=np.float32), 0, None)
    scale = max(float(np.nanmax(reference)), 1e-6)
    curves = np.empty((6, len(reference)), dtype=np.float32)
    curves[0] = reference

    # Negative channels remain pointwise at or just below ELP, preventing a
    # negative raw subtraction fraction while staying below 3% local variation.
    for channel_index in range(1, 6):
        curves[channel_index] = np.clip(
            reference - np.abs(rng.normal(0, scale * analytical_noise_fraction, len(reference))),
            0,
            None,
        )

    for component in components:
        clone_type = component["clone_type"]
        positive_channels = POSITIVE_CHANNELS.get(clone_type)
        if not positive_channels:
            continue
        if rng.random() < incomplete_probability:
            subtraction_strength = float(rng.uniform(.45, .75))
        else:
            subtraction_strength = float(rng.uniform(.88, 1.00))
        # Follow the complete visible ELP abnormality between its shoulders.
        # A metadata Gaussian is only a locator; it must not dictate a narrower
        # subtraction shape than the peak actually displayed by Phoresis.
        peak_profile = delimit_component_peak(reference, x, component, components)["profile"]
        for channel in positive_channels:
            channel_index = CHANNELS.index(channel)
            curves[channel_index] = np.clip(curves[channel_index] - peak_profile * subtraction_strength, 0, None)
    return curves.astype(np.float16)


def generate_validated_channels(elp_curve, x, components, rng, morphology="none", max_attempts=12, **kwargs):
    """Generate only finite, range-safe, clone-specific ISUB arrays."""
    last_validation = None
    for _ in range(max_attempts):
        curves = generate_channels(elp_curve, x, components, rng, **kwargs)
        last_validation = validate_isub_pattern(curves.astype(np.float32), x, components, morphology)
        if last_validation["valid"]:
            return curves, last_validation
    return None, last_validation


def generate_channels_from_row(elp_curve, row, x, rng, **kwargs) -> np.ndarray:
    components = components_from_row(row, x, np.asarray(elp_curve, dtype=np.float32))
    return generate_channels(elp_curve, x, components, rng, **kwargs)


def generate_validated_channels_from_row(elp_curve, row, x, rng, **kwargs):
    components = components_from_row(row, x, np.asarray(elp_curve, dtype=np.float32))
    morphology = str(row.get("Biclonal_Morphology", "none"))
    return generate_validated_channels(elp_curve, x, components, rng, morphology=morphology, **kwargs)
