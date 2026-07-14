"""
Phase segmentation for RH20T-derived stacking episodes.

Splits one episode into a sequence of interaction-aware primitives, following
ManiLong-Shot's three-phase scheme (pre-contact, grasping, post-contact).

CONTACT DETECTION IS FORCE-DRIVEN, NOT GRIPPER-WIDTH-GATED. This was not the
original design -- it changed after checking two confirmed real grasp events
against raw data and finding gripper width behaves in two INCOMPATIBLE ways
across them:
  - one real grasp: sustained moderate force (2-4N) for ~10+ seconds, gripper
    width holding a STABLE plateau far from its minimum (object has nonzero
    width, so "holding it" != "fingers fully closed").
  - another real grasp: brief sharp force spikes (>20N for under a second
    each) with gripper width actively CHANGING at the same moments, not
    holding any stable value.
Gating on "gripper width below some threshold" -- the original approach,
matching ManiLong-Shot's own gripper-state-based decomposition -- was
confirmed to over-segment one of these patterns or under-segment the other
depending on which one a given episode happened to exhibit. Force was the
one signal that behaved consistently across both, so it is now the sole
gating signal; gripper width is retained in AlignedSignal purely for
plotting/diagnostics and potential downstream ML features, not for gating.

See segment_phases()'s docstring for the exact detection logic (debounce +
gap-merge) and the calibration evidence behind it.

A long-horizon task (e.g. stacking N blocks) produces N repetitions of the
[pre-contact, grasping, post-contact] cycle. This module detects cycle
boundaries and assigns each frame in the episode to exactly one
(cycle_index, phase) pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from rh20t_loader import SceneInfo, load_force_torque, load_gripper, get_primary_serial


# ---------------------------------------------------------------------------
# Signal extraction + smoothing
# ---------------------------------------------------------------------------

@dataclass
class AlignedSignal:
    """Force and gripper signal resampled onto a single common timestamp axis."""
    timestamps_ms: np.ndarray      # (T,)
    force_mag: np.ndarray          # (T,) smoothed force magnitude, Newtons
    force_mag_raw: np.ndarray      # (T,) unsmoothed, kept for inspection/plots
    gripper_width: np.ndarray      # (T,) smoothed gripper width, mm
    gripper_width_raw: np.ndarray  # (T,) unsmoothed


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average with edge padding (reflect), window in samples."""
    if window <= 1:
        return x.copy()
    pad = window // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(window) / window
    smoothed = np.convolve(padded, kernel, mode="valid")
    # convolve with 'valid' on a symmetric pad can be off by one for even windows;
    # trim/pad to guarantee exact length match with the input.
    if len(smoothed) > len(x):
        smoothed = smoothed[: len(x)]
    elif len(smoothed) < len(x):
        smoothed = np.pad(smoothed, (0, len(x) - len(smoothed)), mode="edge")
    return smoothed


def load_aligned_signal(
    scene: SceneInfo,
    smoothing_window_s: float = 0.5,
) -> Optional[AlignedSignal]:
    """
    Loads force-torque and gripper width, resamples gripper width onto the
    force-torque timestamp axis (force_torque is usually higher-rate / the
    denser of the two in RH20T-style data), and smooths both with a moving
    average sized in real seconds rather than a fixed sample count -- this
    matters because, as observed, episodes in this dataset vary a lot in both
    duration and sample density.
    """
    ft = load_force_torque(scene, base_frame=True)
    grip = load_gripper(scene)
    if not ft or not grip:
        return None

    ft_serial = get_primary_serial(scene, ft)
    grip_serial = get_primary_serial(scene, grip)
    if ft_serial is None or grip_serial is None:
        return None

    ft_entries = ft[ft_serial]
    ft_timestamps = np.array([e["timestamp"] for e in ft_entries], dtype=np.float64)
    force_mag_raw = np.array([np.linalg.norm(e["zeroed"][:3]) for e in ft_entries])

    grip_dict = grip[grip_serial]
    grip_timestamps = np.array(sorted(grip_dict.keys()), dtype=np.float64)
    grip_widths = np.array([grip_dict[t]["gripper_info"][0] for t in sorted(grip_dict.keys())])

    if len(ft_timestamps) < 2 or len(grip_timestamps) < 2:
        return None

    # Resample gripper width onto the force-torque timestamp axis via linear
    # interpolation, so every (force, gripper) pair below shares one clock.
    gripper_width_aligned = np.interp(ft_timestamps, grip_timestamps, grip_widths)

    # Convert the requested smoothing window from seconds to samples using the
    # episode's actual sample rate (don't assume 10Hz -- this dataset's real
    # effective rate has been observed lower than the documented spec).
    duration_s = (ft_timestamps[-1] - ft_timestamps[0]) / 1000.0
    sample_rate_hz = len(ft_timestamps) / duration_s if duration_s > 0 else 10.0
    window_samples = max(1, int(round(smoothing_window_s * sample_rate_hz)))
    if window_samples % 2 == 0:
        window_samples += 1  # odd window centers more cleanly

    force_mag_smooth = _moving_average(force_mag_raw, window_samples)
    gripper_width_smooth = _moving_average(gripper_width_aligned, window_samples)

    return AlignedSignal(
        timestamps_ms=ft_timestamps,
        force_mag=force_mag_smooth,
        force_mag_raw=force_mag_raw,
        gripper_width=gripper_width_smooth,
        gripper_width_raw=gripper_width_aligned,
    )


# ---------------------------------------------------------------------------
# State detection (open/closed, contact/free) with minimum dwell time
# ---------------------------------------------------------------------------

def _merge_close_regions(binary_signal: np.ndarray, timestamps_ms: np.ndarray, max_gap_ms: float) -> np.ndarray:
    """
    Fuses two adjacent True regions into one if the False gap between them is
    shorter than max_gap_ms of real time. This is what lets several sharp,
    brief contact spikes that are close together in time (confirmed real
    pattern: multiple >10N force spikes within ~1-3 seconds of each other
    during a single grasp-and-lift) get treated as ONE contact event rather
    than several separate ones.
    """
    out = binary_signal.copy()
    n = len(out)
    i = 0
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            gap_duration_ms = timestamps_ms[min(j, n - 1)] - timestamps_ms[i]
            # only fuse a False gap that has a True region on BOTH sides of it
            if i > 0 and j < n and gap_duration_ms <= max_gap_ms:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _debounce_by_time(binary_signal: np.ndarray, timestamps_ms: np.ndarray, min_dwell_ms: float,
                       max_iterations: int = 10) -> np.ndarray:
    """
    Removes state runs that don't persist for at least min_dwell_ms of REAL TIME
    (not sample count). This matters because converting a time window to a sample
    count first (e.g. min_dwell_s * sample_rate_hz) silently rounds to 0 or 1 at
    low effective sample rates -- which was confirmed to happen on this dataset's
    real episodes (2.5Hz effective rate -> a 0.5s dwell window rounds to 1 sample,
    making the debounce a complete no-op). Working in milliseconds throughout
    sidesteps that failure mode regardless of sample rate.

    Iterates to a fixed point (bounded by max_iterations): removing one short run
    can merge its neighbors into a single longer run, which may itself still be
    too short and need removing in a subsequent pass.
    """
    out = binary_signal.copy()
    for _ in range(max_iterations):
        changed = False
        n = len(out)
        i = 0
        while i < n:
            j = i
            while j < n and out[j] == out[i]:
                j += 1
            run_duration_ms = timestamps_ms[j - 1] - timestamps_ms[i]
            if run_duration_ms < min_dwell_ms and i > 0:
                out[i:j] = out[i - 1]
                changed = True
            i = j
        if not changed:
            break
    return out


@dataclass
class PhaseSegmentation:
    """Per-frame phase labels plus the cycle (primitive group) each frame belongs to."""
    timestamps_ms: np.ndarray
    phase: np.ndarray          # array of str, one of "pre_contact", "grasping", "post_contact"
    cycle_index: np.ndarray    # int array, which pick-place cycle (0-indexed) each frame belongs to
    n_cycles: int
    force_threshold: float
    gripper_closed_threshold: float
    min_dwell_s: float


def segment_phases(
    signal: AlignedSignal,
    force_percentile_threshold: float = 90.0,
    min_dwell_s: float = 0.3,
    max_merge_gap_s: float = 6.0,
) -> PhaseSegmentation:
    """
    Segments one episode into pre-contact / grasping / post-contact primitives,
    repeated once per pick-place cycle.

    --- WHY THIS VERSION LOOKS DIFFERENT FROM EARLIER ITERATIONS ---
    Two real, confirmed grasp events in this dataset turned out to have
    INCOMPATIBLE gripper-width signatures:
      - one real grasp (video_2, t~85-100s): sustained moderate force (2-4N)
        for ~10+ seconds, gripper width held at a STABLE 44-66mm plateau the
        entire time -- never near its minimum.
      - another real grasp (video_1, t~25-29s): force spikes as high as
        22.8N but each spike lasts under a second, with gripper width
        actively transitioning (7->22->44mm) AT THE SAME TIME, not holding
        any stable value.
    Gripper width therefore does NOT reliably indicate "currently grasping"
    on this dataset: it can sit far from its minimum during a real hold (the
    minimum corresponds to "fingers closed on nothing", not "holding a
    block", since blocks have nonzero width), and it can be actively
    changing value during a real grasp/release event rather than settling.
    Gating on gripper width (the original ManiLong-Shot-style approach, and
    earlier versions of this function) was confirmed to both over- and
    under-segment depending on which pattern a given episode happened to hit.

    THE FIX: use force alone as the contact detector (it was the one signal
    that behaved consistently across both real examples), and explicitly
    handle BOTH of the confirmed real patterns -- brief sharp spikes AND
    sustained moderate elevation -- by merging any two high-force regions
    that are close together in time into one event, rather than requiring
    one single dwell pattern to fit every real grasp.

    Gripper width is still returned in AlignedSignal for plotting/diagnostics
    and downstream use (e.g. as a future ML feature), but no longer gates
    the phase decision.

    force_percentile_threshold: percentile of this episode's OWN smoothed force
        distribution used as the "in contact" cutoff. Using a per-episode
        percentile rather than a fixed Newton value is more robust across
        episodes of different length/dynamics.
    min_dwell_s: minimum real-world seconds a HIGH-FORCE run must last, BEFORE
        gap-merging, to seed a contact region at all. Kept short (default
        0.3s) since confirmed real spikes can be under a second long.
    max_merge_gap_s: two high-force regions separated by a low-force gap
        shorter than this are fused into a single grasping event. DEFAULT
        CALIBRATED AGAINST REAL GROUND TRUTH: on a real episode with a known
        true count of 5 stacked blocks, raw detected regions had a clear gap
        structure -- small gaps (0.75-6.43s, same real grasp's sub-events)
        vs. large gaps (10-49s, genuinely separate grasps). 6.0s sits right
        at that natural split: it collapsed the same episode's 11 raw
        detected regions down to 7 (close to the true 5, with 1-2 extra
        plausibly real adjustment/re-grip touches), while leaving two OTHER
        real episodes' cycle counts completely unchanged (their real region
        gaps were already either well under or well over 6s either way).
        This is a heuristic tuned for generalization across episodes, not a
        value that will exactly reproduce every episode's true block count --
        real demonstrations include genuine extra contact (taps, alignment
        adjustments) that doesn't map 1:1 onto "number of objects".

    Logic:
      - "grasping" = force ABOVE threshold, debounced (drop sub-min_dwell_s
        blips), THEN gap-merged (fuse nearby regions into one event).
      - "pre_contact" = the stretch immediately BEFORE a grasping stretch.
      - "post_contact" = the stretch immediately AFTER a grasping stretch, up
        to (but not including) the next pre_contact.
      - Frames before the first grasp or after the last release are folded
        into the adjacent pre_contact/post_contact, since every frame in a
        demonstration belongs to some primitive.
    """
    force_threshold = float(np.percentile(signal.force_mag, force_percentile_threshold))

    # Gripper closed-threshold is computed and returned for plotting/diagnostic
    # purposes ONLY -- it is NOT used to gate the phase decision (see docstring).
    gmin, gmax = float(signal.gripper_width.min()), float(signal.gripper_width.max())
    gripper_closed_threshold = gmin + 0.5 * (gmax - gmin)

    min_dwell_ms = min_dwell_s * 1000.0
    max_merge_gap_ms = max_merge_gap_s * 1000.0

    is_high_force_raw = signal.force_mag > force_threshold

    # 1) drop sub-min_dwell_s blips (kills single-sample noise spikes that
    #    cross threshold for one frame only)
    is_contact = _debounce_by_time(is_high_force_raw, signal.timestamps_ms, min_dwell_ms)
    # 2) fuse nearby contact regions into one grasping event (handles the
    #    confirmed "multiple sharp spikes within a few seconds" pattern)
    is_grasping = _merge_close_regions(is_contact, signal.timestamps_ms, max_merge_gap_ms)

    n = len(signal.timestamps_ms)
    phase = np.full(n, "pre_contact", dtype=object)
    cycle_index = np.zeros(n, dtype=int)

    # Walk through runs of is_grasping to assign phases and cycle indices.
    current_cycle = 0
    i = 0
    last_grasp_end = -1
    while i < n:
        if is_grasping[i]:
            j = i
            while j < n and is_grasping[j]:
                j += 1
            # [i, j) is one grasping run
            phase[i:j] = "grasping"
            cycle_index[i:j] = current_cycle
            # everything since the end of the previous grasp (or episode start)
            # up to this grasp's start is pre_contact for THIS cycle
            phase[last_grasp_end + 1 : i] = "pre_contact"
            cycle_index[last_grasp_end + 1 : i] = current_cycle
            last_grasp_end = j - 1
            current_cycle += 1
            i = j
        else:
            i += 1

    # Trailing frames after the last grasp release belong to that cycle's post_contact.
    if last_grasp_end >= 0:
        phase[last_grasp_end + 1 :] = "post_contact"
        cycle_index[last_grasp_end + 1 :] = current_cycle - 1
    # If no grasp was ever detected, the whole episode stays labeled pre_contact
    # in cycle 0 -- segment_phases() never raises on a "no contact found" episode,
    # since some real episodes/scenes can fail to register a clean grasp signal
    # and that should surface as a downstream filtering decision, not a crash.

    n_cycles = max(current_cycle, 1) if last_grasp_end >= 0 else 0

    return PhaseSegmentation(
        timestamps_ms=signal.timestamps_ms,
        phase=phase,
        cycle_index=cycle_index,
        n_cycles=n_cycles,
        force_threshold=force_threshold,
        gripper_closed_threshold=gripper_closed_threshold,
        min_dwell_s=min_dwell_s,
    )


# ---------------------------------------------------------------------------
# Convenience: run end-to-end on one scene
# ---------------------------------------------------------------------------

def segment_scene(
    scene: SceneInfo,
    smoothing_window_s: float = 0.5,
    force_percentile_threshold: float = 90.0,
    min_dwell_s: float = 0.3,
    max_merge_gap_s: float = 6.0,
) -> Optional[tuple[AlignedSignal, PhaseSegmentation]]:
    signal = load_aligned_signal(scene, smoothing_window_s=smoothing_window_s)
    if signal is None:
        return None
    seg = segment_phases(
        signal,
        force_percentile_threshold=force_percentile_threshold,
        min_dwell_s=min_dwell_s,
        max_merge_gap_s=max_merge_gap_s,
    )
    return signal, seg