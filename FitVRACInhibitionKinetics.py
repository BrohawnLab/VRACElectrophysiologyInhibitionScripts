#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FitVRACInhibitionKinetics.py - VRAC whole-cell time-course extraction and
kinetic fitting of DCPIB inhibition and washout.

Author:   Antony Lurie (Stephen G. Brohawn Lab, University of California,
          Berkeley). Written with the assistance of Google Gemini 3.1 Pro and
          Claude Opus 5 (Anthropic).
Used in:  Lurie A. et al., "Inhibitor-bound LRRC8A:C volume-regulated anion
          channel structures suggest a lipid-dependent mechanism for channel
          block" (inhibition and washout time constants of LRRC8A:C channels).
License:  GNU General Public License v3.0 (see LICENSE).

PURPOSE
    Extracts the mean current at +60 mV from a series of ClampEx voltage-family
    records (.abf) belonging to one cell, builds a current-vs-time trace, and fits
    inhibition (exponential decay) and washout (exponential association) kinetics.

RECORDING ASSUMPTIONS (defaults; all adjustable in the CONFIGURATION section)
    * One .abf file per record, named <cell_prefix>_NNNN.abf (ClampEx default).
    * Each record is a voltage family: -100 to +100 mV in 20 mV steps from a
      0 mV holding potential, so sweep index 8 is the +60 mV step.
    * Current is the mean over 0.61-0.66 s of that sweep. The script checks in
      every record that the command potential over this window really is +60 mV.
    * Time of each record = its ClampEx start time relative to the first file.

WORKFLOW
    Run as two cells in Spyder (or any IDE that runs "# %%" cells) - three if
    you use the optional middle one:

        PART 1   Extract currents, save CSV, plot the raw time course.
        PART 1B  OPTIONAL. Drop bad records from the plot and/or set axis limits.
        PART 2   Normalize, fit inhibition/washout kinetics, plot and save.

    Set `data_dir` and `cell_prefix` before Part 1. In Part 2, choose the
    normalization record (`peak_record`; default = largest current), the first
    and last records of the inhibition and washout phases (`inhib_range`,
    `wash_range`), and any records to leave out of the fits
    (`fit_exclude_records`).

    Records are always identified by the 4-digit number in their FILENAME
    (e.g. "_0016" -> record 16), never by a running index, so skipped or missing
    records can never shift the numbering.

MODELS (current normalized to the peak record, I / I_max; t in minutes, with
t = 0 at the first record of each fit window)
    Inhibition:  I(t) = span * exp(-t / tau) + plateau
    Washout:     I(t) = start + (plateau - start) * (1 - exp(-t / tau))
    Fitted by bounded non-linear least squares (scipy.optimize.curve_fit).

OUTPUTS (written to `output_dir`, or to `data_dir` if left empty)
    <cell_prefix>_timecourse.csv         current at +60 mV for every record
    <cell_prefix>_Kinetics_Plot.png      normalized time course with fits
    <cell_prefix>_Kinetics_Results.txt   tau (min), all fit parameters +/- SE,
                                         R^2, bounds, settings and warnings

REQUIREMENTS
    Python 3 with numpy, pandas, scipy, matplotlib and pyabf.
"""

# %% ==========================================================================
# PART 1: DATA EXTRACTION & INITIAL VISUALIZATION
# =============================================================================
import os
import re
import glob
import numpy as np
import pandas as pd
import pyabf
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1. CONFIGURATION
# -----------------------------------------------------------------------------
# data_dir needs the full path to the folder containing .abf files
# cell_prefix needs the full .abf file name(s) excluding the numbering suffix
# and file type (i.e. "_0000.abf" should be excluded)

data_dir = ""
cell_prefix = ""

# Where to write the CSV / plots. None -> same folder as the data.
output_dir = ""

# --- Measurement window -------------------------------------------------------
time_window_start = 0.61   # s, start of the averaging window within the sweep
time_window_end = 0.66     # s, end of the averaging window within the sweep

# --- Which sweep is +60 mV ----------------------------------------------------
target_voltage_mV = 60     # the test potential you want to quantify
target_sweep = 8           # sweep index expected to be +60 mV (-100 + 8*20)
# auto_find_sweep:
#   True  -> ignore `target_sweep` and pick, in each file, the sweep whose
#            command potential over the measurement window equals
#            `target_voltage_mV`. Safest if protocols ever differ.
#   False -> use `target_sweep` (original behaviour). Either way the script
#            AUTOMATICALLY checks, in every single record, that the command
#            potential across the measurement window really is
#            `target_voltage_mV` and is constant there. You do not have to
#            verify this by hand. Any record that fails is skipped and the
#            reason is printed; if every record fails, the script stops with an
#            error instead of silently analysing the wrong voltage.
auto_find_sweep = False

# --- Optional leak/baseline subtraction (default OFF = original behaviour) -----
# Set to e.g. (0.05, 0.15) to subtract the mean current over that window (at the
# 0 mV holding potential) from the +60 mV measurement. None -> no subtraction.
baseline_window = None

# --- Sanity reporting ---------------------------------------------------------
# Flag inter-record intervals longer than this multiple of the median interval.
# Useful for spotting where you paused, or where a *different cell's* recording
# was accidentally appended to this prefix.
gap_warn_factor = 3.0

# -----------------------------------------------------------------------------
# 2. HELPERS
# -----------------------------------------------------------------------------
_REC_RE = re.compile(r"_(\d{4})\.abf$", re.IGNORECASE)


def record_id(value):
    """Normalize a reference to a record into its canonical 4-digit ID string.

    Exactly three patterns are accepted, tried in this order. Nothing else is
    matched - anything that fits none of them raises ValueError rather than
    guessing:

      1. "..._NNNN.abf"  -> NNNN    underscore + 4 digits + ".abf" AT THE END
      2. "..._NNNN"      -> NNNN    underscore + 4 digits AT THE END
      3. "N" ... "NNNN"  -> NNNN    a bare number, nothing else in the string

    Only the trailing "_NNNN" is ever read, so digits elsewhere in a filename -
    the date, the cell number, a mutation residue - can never be mistaken for a
    record number:

      251126_Cell9_hsAC_WT_0016.abf          -> "0016"   (not 251126, not 9)
      251126_Cell1_hsAC_I15961D_R103A_16.abf -> ValueError (only 2 digits)
      251126_Cell16_hsAC_WT.abf              -> ValueError (no trailing _NNNN)

    Where each branch is actually reached:

      * Filenames, read off disk in Part 1, ALWAYS take pattern 1 - the glob
        only returns names ending in "_NNNN.abf", so patterns 2 and 3 can
        never see a filename.
      * Config values you type in Parts 1B/2 (peak_record, exclude_records,
        fit_exclude_records, inhib_range, wash_range) take whichever branch
        matches: a plain int (16) skips the patterns entirely via the
        isinstance fast-path below; "_0016" takes pattern 2; "16" or "0016"
        takes pattern 3.

    So pattern 3 exists only to let you write a record number as a quoted
    string, e.g. peak_record = "16", instead of the bare int 16.
    """
    if isinstance(value, (int, np.integer)):
        return f"{int(value):04d}"
    s = str(value).strip()
    for pattern in (_REC_RE, re.compile(r"_(\d{4})$"), re.compile(r"^(\d{1,4})$")):
        m = pattern.search(s)
        if m:
            return f"{int(m.group(1)):04d}"
    raise ValueError(
        f"Cannot interpret {value!r} as a record identifier. Use 16, '16', "
        f"'0016', '_0016' or a filename ending in '_0016.abf'.")


def record_ids(values):
    """Normalize a list/tuple/set of record references. None -> empty list."""
    if values is None:
        return []
    if isinstance(values, (str, int, np.integer)):
        values = [values]
    return [record_id(v) for v in values]


def _mean_in_window(abf, t_start, t_end):
    """Mean of sweepY over [t_start, t_end) seconds, plus the command level."""
    i0 = int(round(t_start * abf.dataRate))
    i1 = int(round(t_end * abf.dataRate))
    i0 = max(i0, 0)
    i1 = min(i1, len(abf.sweepY))
    if i1 <= i0:
        raise ValueError("Measurement window is empty or outside the sweep.")
    cmd = abf.sweepC[i0:i1]
    return float(np.mean(abf.sweepY[i0:i1])), float(np.mean(cmd)), float(np.ptp(cmd))


def plot_timecourse(df_plot, title, xlim=None, ylim=None, ylabel="Raw Current (pA)",
                    ycol="Avg_Current_pA", dropped=None):
    """Scatter plot of the time course with each point labelled by its record number."""
    fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
    ax.scatter(df_plot["Time_min"], df_plot[ycol], color="black", zorder=3)

    yr = float(df_plot[ycol].max() - df_plot[ycol].min())
    spacer = (yr * 0.03) if yr > 0 else max(abs(float(df_plot[ycol].iloc[0])) * 0.03, 1e-9)

    # clip_on keeps the labels of off-screen points from spilling outside the axes
    # when manual x/y limits are in use.
    for _, row in df_plot.iterrows():
        ax.text(row["Time_min"], row[ycol] + spacer, str(int(row["Record_Num"])),
                ha="center", va="bottom", fontsize=9, color="blue", clip_on=True)

    if dropped:
        title = title + "\nexcluded: " + ", ".join(dropped)

    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.6)

    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(df_plot[ycol].min() - spacer * 2, df_plot[ycol].max() + spacer * 4)
    if xlim is not None:
        ax.set_xlim(*xlim)

    fig.tight_layout()
    plt.show()
    return fig, ax


# -----------------------------------------------------------------------------
# 3. ABF DATA EXTRACTION
# -----------------------------------------------------------------------------
out_dir = output_dir or data_dir
output_csv = os.path.join(out_dir, f"{cell_prefix}_timecourse.csv")
output_plot_path = os.path.join(out_dir, f"{cell_prefix}_Kinetics_Plot.png")
output_txt = os.path.join(out_dir, f"{cell_prefix}_Kinetics_Results.txt")

file_pattern = os.path.join(data_dir, f"{cell_prefix}_[0-9][0-9][0-9][0-9].abf")
abf_files = sorted(glob.glob(file_pattern))

if not abf_files:
    raise FileNotFoundError(
        f"No files matching '{os.path.basename(file_pattern)}' in {data_dir}"
    )

results, skipped = [], []
t0 = None

print(f"Found {len(abf_files)} files for '{cell_prefix}'. Extracting...")

for file_path in abf_files:
    fname = os.path.basename(file_path)
    rid = record_id(fname)

    try:
        abf = pyabf.ABF(file_path)
    except Exception as exc:                                    # unreadable file
        skipped.append((rid, f"could not be opened ({exc.__class__.__name__})"))
        continue

    # Time origin is the FIRST file on disk, even if that record is unusable,
    # so t = 0 always means "start of the recording".
    if t0 is None:
        t0 = abf.abfDateTime
    elapsed_sec = (abf.abfDateTime - t0).total_seconds()

    # --- choose the sweep ----------------------------------------------------
    sweep_used, v_meas = None, np.nan
    if auto_find_sweep:
        for s in abf.sweepList:
            abf.setSweep(s)
            _, v, spread = _mean_in_window(abf, time_window_start, time_window_end)
            if spread < 1.0 and abs(v - target_voltage_mV) < 1.0:
                sweep_used, v_meas = s, v
                break
        if sweep_used is None:
            skipped.append((rid, f"no sweep at {target_voltage_mV} mV "
                                 f"({abf.sweepCount} sweeps present)"))
            continue
    else:
        if target_sweep not in abf.sweepList:
            skipped.append((rid, f"sweep {target_sweep} missing "
                                 f"(only {abf.sweepCount} sweeps recorded)"))
            continue
        abf.setSweep(target_sweep)
        sweep_used = target_sweep

    # --- measure -------------------------------------------------------------
    current_pA, v_meas, v_spread = _mean_in_window(abf, time_window_start, time_window_end)

    if v_spread > 1.0:
        skipped.append((rid, f"command potential is not constant across the "
                             f"{time_window_start}-{time_window_end} s window "
                             f"(spans {v_spread:.0f} mV) - window falls outside the step"))
        continue
    if abs(v_meas - target_voltage_mV) > 1.0:
        skipped.append((rid, f"sweep {sweep_used} is {v_meas:.0f} mV, "
                             f"not {target_voltage_mV} mV"))
        continue

    if baseline_window is not None:
        base_pA, _, _ = _mean_in_window(abf, baseline_window[0], baseline_window[1])
        current_pA -= base_pA

    results.append({
        "Record_ID": rid,                       # "0016"  <- from the filename
        "Record_Num": int(rid),                 # 16      <- same thing, as an int
        "File": fname,
        "Time_Since_Start_sec": elapsed_sec,
        "Time_min": elapsed_sec / 60.0,
        "Avg_Current_pA": current_pA,
        "Sweep_Used": sweep_used,
        "Vcmd_mV": v_meas,
    })

if skipped:
    print(f"\nSkipped {len(skipped)} record(s):")
    for rid, why in skipped:
        print(f"   _{rid}: {why}")

if not results:
    raise RuntimeError(
        f"No usable records were extracted from {len(abf_files)} file(s) - see the "
        f"reasons listed above. Check `target_sweep` / `target_voltage_mV` and the "
        f"measurement window.")

df = pd.DataFrame(results).sort_values("Record_Num").reset_index(drop=True)
df.to_csv(output_csv, index=False)

# -----------------------------------------------------------------------------
# 4. REPORT
# -----------------------------------------------------------------------------
print(f"\nExtracted {len(df)} records "
      f"({df['Record_ID'].iloc[0]} - {df['Record_ID'].iloc[-1]}) -> {output_csv}")

intervals = df["Time_min"].diff().iloc[1:]
if len(intervals) > 0:
    med = float(intervals.median())
    print(f"\nMedian interval between records: {med * 60:.1f} s")
    big = [(df['Record_ID'].iloc[i - 1], df['Record_ID'].iloc[i], intervals.iloc[i - 1])
           for i in range(1, len(df)) if intervals.iloc[i - 1] > gap_warn_factor * med]
    if big:
        print(f"Unusually long gaps (> {gap_warn_factor}x median) - a pause, or the "
              f"start of a different cell appended to this prefix?")
        for a, b, g in big:
            print(f"   _{a} -> _{b}: {g:.2f} min")

imax = df["Avg_Current_pA"].idxmax()
print(f"\nLargest current: record _{df['Record_ID'].iloc[imax]} "
      f"= {df['Avg_Current_pA'].iloc[imax]:.0f} pA at t = {df['Time_min'].iloc[imax]:.2f} min")

# `df_view` is what Parts 1B and 2 operate on. Part 1B may replace it; if you
# never run Part 1B, Part 2 simply uses every record.
df_view = df.copy()

plot_timecourse(df_view, f"Identify Record Numbers for: {cell_prefix}")
print("\nPart 1 complete. Run Part 1B to exclude records / set axis limits, "
      "or go straight to Part 2.")


# %% ==========================================================================
# PART 1B: OPTIONAL - EXCLUDE BAD RECORDS AND/OR SET AXIS LIMITS
# =============================================================================
# Everything here is optional. Leave all three as None / [] and this cell just
# redraws the autoscaled plot from Part 1.
#
# Records dropped here are removed from the time course completely: they
# disappear from this plot AND from Part 2 (plot, normalization and fits).
# Use it for records that are not real measurements of this cell - a ruptured
# patch, or files from a different cell saved under the same prefix.
#
# For points that ARE real but that you merely do not want the fit to see
# (a transient destabilization or partial reseal), use `fit_exclude_records`
# in Part 2 instead - those stay visible on the plot.
# -----------------------------------------------------------------------------

# Records to remove. Filename-based; any of these forms work and can be mixed:
#   [31], ["0031"], ["_0031"], ["251126_Cell9_hsAC_WT_0031.abf"]
exclude_records = []

# Manual axis limits, or None to autoscale.
manual_xlim = None          # e.g. (0, 25)   minutes
manual_ylim = None          # e.g. (-200, 2000)  pA
# -----------------------------------------------------------------------------

_excl = record_ids(exclude_records)
_missing = [r for r in _excl if r not in set(df["Record_ID"])]
if _missing:
    raise ValueError(f"exclude_records refers to records that do not exist: "
                     f"{['_' + m for m in _missing]}")

df_view = df[~df["Record_ID"].isin(_excl)].reset_index(drop=True)
if df_view.empty:
    raise ValueError("You excluded every record.")

print(f"Excluded {len(_excl)} record(s): {['_' + r for r in _excl] or 'none'}")
print(f"{len(df_view)} record(s) remain "
      f"(_{df_view['Record_ID'].iloc[0]} - _{df_view['Record_ID'].iloc[-1]})")
print(f"x-limits: {manual_xlim or 'auto'}   y-limits: {manual_ylim or 'auto'}")

_imax = df_view["Avg_Current_pA"].idxmax()
print(f"Largest remaining current: record _{df_view['Record_ID'].iloc[_imax]} "
      f"= {df_view['Avg_Current_pA'].iloc[_imax]:.0f} pA")

plot_timecourse(df_view, f"Rescaled: {cell_prefix}",
                xlim=manual_xlim, ylim=manual_ylim,
                dropped=["_" + r for r in _excl])


# %% ==========================================================================
# PART 2: KINETIC FITTING & FINAL REPORTING
# =============================================================================
from scipy.optimize import curve_fit
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# -----------------------------------------------------------------------------
# 2.1  RECORD SELECTION
#      All records are named by the 4-digit number in their filename.
#      16, "16", "0016" and "_0016" all mean the same record.
# -----------------------------------------------------------------------------

# peak_record : record used as I_max for normalization (everything is divided by
#               its current). Choose the LARGEST current in the trace.
#               Default: None -> the script picks the maximum automatically.
peak_record = None

# inhib_range : (first, last) records of the DCPIB inhibition phase, inclusive.
#               Set to None to skip the inhibition fit.
#               Default: None
inhib_range = None

# wash_range  : (first, last) records of the washout phase, inclusive.
#               Set to None to skip the washout fit (e.g. patch ruptured).
#               Default: None
wash_range = None

# fit_exclude_records : records inside the ranges above that should NOT be fitted
#               (patch destabilized -> artificially high; partial reseal ->
#               artificially low). They REMAIN VISIBLE on the plot, drawn as
#               open red circles, but contribute nothing to the fit.
#               Default: []
fit_exclude_records = []

# -----------------------------------------------------------------------------
# 2.2  FIT CONSTRAINTS
#      Format: ([lower bounds], [upper bounds]). Use np.inf / -np.inf for none.
#      All values are in NORMALIZED current units (I / I_peak_record).
# -----------------------------------------------------------------------------

# Inhibition model:  I(t) = span * exp(-t / tau) + plateau
#   span    : amplitude that decays away
#   tau     : inhibition time constant, MINUTES
#   plateau : residual current left by the inhibitor (0 = complete block)
# Default: ([0.0, 0.0, 0.0], [np.inf, np.inf, 1.0])
inhib_bounds = (
    [0.0,    0.0,    0.0],      # lower: span >= 0, tau > 0, plateau >= 0
    [np.inf, np.inf, 1.0],      # upper: span/tau unlimited, plateau <= 1.0
)

# Washout model:  I(t) = start + (plateau - start) * (1 - exp(-t / tau))
#   start   : current at the beginning of the washout window
#   plateau : current recovered to at t = infinity
#   tau     : washout time constant, MINUTES
# Default: ([0.0, 0.0, 0.0], [1.0, 1.3, np.inf])
# NOTE the parameter ORDER here is (start, plateau, tau) - different from the
# inhibition model, where tau is second.
wash_bounds = (
    [0.0, 0.0, 0.0],            # lower: start >= 0, plateau >= 0, tau > 0
    [1.0, 1.3, np.inf],         # upper: start <= 1.0, plateau <= 1.3, tau unlimited
)

# -----------------------------------------------------------------------------
# 2.3  PLOT AND OUTPUT OPTIONS
# -----------------------------------------------------------------------------
extrap_minutes = 10.0       # how far past each fit window to draw the dashed
                            # extrapolation. 0 disables it. Default: 10.0
fit_xlim = None             # (min, max) minutes, or None to autoscale
fit_ylim = None            # (min, max) I/Imax, or None to autoscale
save_plot = True            # write the figure to `output_plot_path`
save_results = True         # write the console report below to `output_txt`
                            # ({cell_prefix}_Kinetics_Results.txt, saved next to
                            # the CSV and PNG). Re-running OVERWRITES it, so the
                            # file always matches the settings above.
                            # Default: True
# -----------------------------------------------------------------------------


# === MODELS ==================================================================
def exp_decay(t, span, tau, plateau):
    """Inhibition: exponential decay to a plateau."""
    return span * np.exp(-t / tau) + plateau


def exp_association(t, start, plateau, tau):
    """Washout: exponential association from `start` up to `plateau`."""
    return start + (plateau - start) * (1 - np.exp(-t / tau))


# === FIT MACHINERY ===========================================================
def _clip_to_bounds(p0, bounds, pad=1e-6):
    """Pull an initial guess strictly inside the bounds (curve_fit requires it)."""
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    p0 = np.asarray(p0, float)
    span = np.where(np.isfinite(hi - lo), hi - lo, 1.0)
    return np.clip(p0, lo + pad * np.maximum(span, 1.0), hi - pad * np.maximum(span, 1.0))


def _r_squared(y, y_pred):
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def _bound_warnings(name, popt, perr, bounds, pnames, y_scale):
    """Report parameters that came to rest on a bound (the bound, not the data,
    is then setting the answer - tau included) or that are badly constrained."""
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    msgs = []
    pinned = False
    for v, l, h, n in zip(popt, lo, hi, pnames):
        scale = max(abs(h - l) if np.isfinite(h - l) else abs(v), 1e-9)
        if np.isfinite(l) and abs(v - l) <= 1e-4 * scale:
            msgs.append(f"   ! {name}: '{n}' came to rest ON its LOWER bound ({l:g}). "
                        f"The bound, not the data, is setting this fit - relax it.")
            pinned = True
        if np.isfinite(h) and abs(v - h) <= 1e-4 * scale:
            msgs.append(f"   ! {name}: '{n}' came to rest ON its UPPER bound ({h:g}). "
                        f"The bound, not the data, is setting this fit - relax it.")
            pinned = True
    for v, e, n in zip(popt, perr, pnames):
        # only meaningful for parameters that are actually non-negligible
        if np.isfinite(e) and abs(v) > 0.05 * y_scale and e > 0.5 * abs(v):
            msgs.append(f"   ! {name}: '{n}' is poorly determined "
                        f"({v:.3g} +/- {e:.3g}) - widen the fit window.")
    return msgs, pinned


def _fit_phase(name, sub, model, bounds, pnames, guess):
    """Fit one phase. `sub` must already have fit-excluded records removed."""
    x = sub["Time_min"].to_numpy(float) - float(sub["Time_min"].iloc[0])
    y = sub["Normalized_Current"].to_numpy(float)
    if len(x) < len(pnames):
        raise ValueError(f"{name}: only {len(x)} point(s) left to fit "
                         f"{len(pnames)} parameters.")
    p0 = _clip_to_bounds(guess(x, y), bounds)
    popt, pcov = curve_fit(model, x, y, p0=p0, bounds=bounds, maxfev=50000)
    perr = np.sqrt(np.diag(pcov))
    return dict(name=name, x=x, y=y, popt=popt, perr=perr, bounds=bounds,
                pnames=pnames, model=model, r2=_r_squared(y, model(x, *popt)),
                t_offset=float(sub["Time_min"].iloc[0]), n=len(x),
                records=list(sub["Record_ID"]))


def _guess_decay(x, y):
    plateau = float(np.min(y))
    span = float(y[0] - plateau)
    tau = max((x[-1] - x[0]) / 3.0, 1e-3)
    return [max(span, 1e-6), tau, plateau]


def _guess_assoc(x, y):
    start = float(y[0])
    plateau = float(y[-1])
    tau = max((x[-1] - x[0]) / 3.0, 1e-3)
    return [start, plateau, tau]


# === 1. SELECT AND NORMALIZE =================================================
if "df_view" not in dir():
    raise RuntimeError("Run Part 1 first (df_view is not defined).")

work = df_view.copy()
ids = set(work["Record_ID"])

# Advisory notes raised during selection. Folded into `warnings_` below so they
# reach both the console and the saved results file.
_notes = []
_in_range_ids = set()

_fit_excl = record_ids(fit_exclude_records)
_bad = [r for r in _fit_excl if r not in ids]
if _bad:
    raise ValueError(f"fit_exclude_records refers to records not in the current "
                     f"time course: {['_' + b for b in _bad]}")

# --- peak / normalization ----------------------------------------------------
if peak_record is None:
    _pid = work.loc[work["Avg_Current_pA"].idxmax(), "Record_ID"]
    print(f"peak_record = None -> auto-selected _{_pid}")
else:
    _pid = record_id(peak_record)
    if _pid not in ids:
        raise ValueError(f"peak_record _{_pid} is not in the time course "
                         f"(was it excluded in Part 1B?).")

peak_current = float(work.loc[work["Record_ID"] == _pid, "Avg_Current_pA"].iloc[0])
if peak_current <= 0:
    raise ValueError(f"peak_record _{_pid} has a non-positive current "
                     f"({peak_current:.1f} pA); normalization would flip the trace.")

work["Normalized_Current"] = work["Avg_Current_pA"] / peak_current

if _pid in _fit_excl:
    _notes.append(f"   ! peak_record _{_pid} is also in fit_exclude_records. It is "
                  f"excluded from the fits but still used as the normalization "
                  f"denominator - pick a record you trust, or drop it from the list.")

_true_max = float(work["Avg_Current_pA"].max())
if peak_current < _true_max * 0.999:
    _notes.append(f"   ! _{_pid} ({peak_current:.0f} pA) is not the largest current in "
                  f"the trace ({_true_max:.0f} pA). Normalized values will exceed 1.0, "
                  f"which can push a fit against bounds written in units of I/Imax.")


def _phase_subset(rng, label):
    if rng is None:
        return None
    if len(rng) != 2:
        raise ValueError(f"The {label.lower()} range must be (first, last) - exactly "
                         f"two records - but got {len(rng)}: {rng!r}")
    a, b = sorted(int(record_id(v)) for v in rng)
    sel = work[(work["Record_Num"] >= a) & (work["Record_Num"] <= b)]
    _in_range_ids.update(sel["Record_ID"])
    dropped = sel[sel["Record_ID"].isin(_fit_excl)]
    sel = sel[~sel["Record_ID"].isin(_fit_excl)].copy()
    if sel.empty:
        raise ValueError(f"{label}: no records between _{a:04d} and _{b:04d}.")
    print(f"{label:11s} records _{a:04d}-_{b:04d}: {len(sel)} point(s) fitted"
          + (f", {len(dropped)} excluded ({['_' + r for r in dropped['Record_ID']]})"
             if len(dropped) else ""))
    return sel


print(f"\nNormalizing to record _{_pid} = {peak_current:.0f} pA")
inhib_sub = _phase_subset(inhib_range, "Inhibition")
wash_sub = _phase_subset(wash_range, "Washout")

if inhib_sub is None and wash_sub is None:
    raise ValueError("Both inhib_range and wash_range are None - nothing to fit.")

_stray = [r for r in _fit_excl if r not in _in_range_ids]
if _stray:
    _notes.append(f"   ! {', '.join('_' + r for r in _stray)} in fit_exclude_records "
                  f"fall outside every fit range, so they change no result. They are "
                  f"still ringed on the plot, which may read as misleading.")

# === 2. FIT ==================================================================
fits, warnings_ = [], list(_notes)

if inhib_sub is not None:
    f = _fit_phase("Inhibition", inhib_sub, exp_decay, inhib_bounds,
                   ["span", "tau", "plateau"], _guess_decay)
    f.update(color="red", tau_index=1)
    fits.append(f)

if wash_sub is not None:
    f = _fit_phase("Washout", wash_sub, exp_association, wash_bounds,
                   ["start", "plateau", "tau"], _guess_assoc)
    f.update(color="blue", tau_index=2)
    fits.append(f)

any_pinned = False
for f in fits:
    _msgs, _pin = _bound_warnings(f["name"], f["popt"], f["perr"], f["bounds"],
                                  f["pnames"], float(np.ptp(f["y"])))
    warnings_ += _msgs
    any_pinned = any_pinned or _pin

# === 3. REPORT ===============================================================
# Every line below goes to the console AND into `report`, which is written to
# `output_txt` at the end of this section. The saved file is therefore a verbatim
# copy of the console output, plus a header recording the settings that made it.
report = []


def _say(line=""):
    """Print a line and keep a copy for the results file."""
    print(line)
    report.append(line)


_say("\n=== KINETIC ANALYSIS RESULTS ===")
_say(f"Analysed        : {datetime.now():%Y-%m-%d %H:%M:%S}")
_say(f"Cell            : {cell_prefix}")
_say(f"Data folder     : {data_dir}")
_say(f"Records in trace: {len(work)} "
     f"(_{work['Record_ID'].iloc[0]} - _{work['Record_ID'].iloc[-1]})")
_say(f"Measured        : mean of {time_window_start}-{time_window_end} s "
     f"at {target_voltage_mV:+g} mV"   # +g, not +d: tolerates 60.0 as well as 60
     + (f", baseline {baseline_window[0]}-{baseline_window[1]} s subtracted"
        if baseline_window is not None else ", no baseline subtraction"))
_say(f"Normalized to   : record _{_pid}  ({peak_current:.0f} pA)")
if _fit_excl:
    _say(f"Excluded from fits: {', '.join('_' + r for r in _fit_excl)}")
for f in fits:
    tau = f["popt"][f["tau_index"]]
    params = "  ".join(f"{n}={v:.4g}+/-{e:.2g}"
                       for n, v, e in zip(f["pnames"], f["popt"], f["perr"]))
    _say(f"\n{f['name']}  (n = {f['n']}, records "
         f"_{f['records'][0]}-_{f['records'][-1]})")
    _say(f"   tau = {tau:.3f} min   (t-half = {tau * np.log(2):.3f} min)"
         f"   R2 = {f['r2']:.4f}")
    _say(f"   {params}")
    _say(f"   bounds {f['pnames']}: {list(f['bounds'][0])} to {list(f['bounds'][1])}")
    if f["name"] == "Inhibition":
        plat = f["popt"][2]
        _say(f"   residual current = {plat:.3f} x Imax = {plat * peak_current:.0f} pA "
             f"-> {100 * (1 - plat / (f['popt'][0] + plat)):.1f}% block of the "
             f"current present at the start of the window")
    else:
        plat = f["popt"][1]
        _say(f"   recovery plateau = {plat:.3f} x Imax = {plat * peak_current:.0f} pA")
if warnings_:
    _say("\nWARNINGS:")
    for _w in warnings_:
        _say(_w)
_say("================================")

if save_results:
    with open(output_txt, "w") as _fh:
        _fh.write("\n".join(report).lstrip("\n") + "\n")
    print(f"Results saved to: {output_txt}")

# === 4. PLOT =================================================================
fig, ax = plt.subplots(figsize=(10, 7), dpi=200)

kept = work[~work["Record_ID"].isin(_fit_excl)]
excl = work[work["Record_ID"].isin(_fit_excl)]

ax.scatter(kept["Time_min"], kept["Normalized_Current"], color="black", zorder=3)
if len(excl):
    ax.scatter(excl["Time_min"], excl["Normalized_Current"], facecolors="none",
               edgecolors="firebrick", s=70, linewidths=1.5, zorder=3,
               label="excluded from fit")

_yr = float(work["Normalized_Current"].max() - work["Normalized_Current"].min())
_sp = (_yr * 0.03) if _yr > 0 else 0.03
for _, row in work.iterrows():
    ax.text(row["Time_min"], row["Normalized_Current"] + _sp,
            str(int(row["Record_Num"])), ha="center", va="bottom",
            fontsize=9, color="dimgrey", clip_on=True)

for f in fits:
    xs = np.linspace(0, f["x"].max(), 200)
    tau = f["popt"][f["tau_index"]]
    label = (f"{f['name']} (tau={tau:.3f} min, "
             f"R2={f['r2']:.3f})")
    ax.plot(xs + f["t_offset"], f["model"](xs, *f["popt"]), color=f["color"],
            linewidth=2.5, label=label, zorder=2)
    if extrap_minutes > 0:
        xe = np.linspace(f["x"].max(), f["x"].max() + extrap_minutes, 200)
        ax.plot(xe + f["t_offset"], f["model"](xe, *f["popt"]), color=f["color"],
                linewidth=2.5, linestyle="--", alpha=0.4, zorder=1)

ax.xaxis.set_major_locator(MultipleLocator(2))
ax.xaxis.set_minor_locator(MultipleLocator(1))
ax.yaxis.set_major_locator(MultipleLocator(0.1))
ax.yaxis.set_minor_locator(MultipleLocator(0.05))

ax.set_xlabel("Time (minutes)", fontsize=12)
ax.set_ylabel("Normalized Current (I / I_max)", fontsize=12)
ax.set_title(f"Final Kinetics: {cell_prefix}", fontsize=14)

# Default frame follows the DATA; dashed extrapolations are simply clipped at the
# right-hand edge. Widen `fit_xlim` if you want to watch a curve reach its plateau.
if fit_xlim is not None:
    ax.set_xlim(*fit_xlim)
else:
    ax.set_xlim(float(work["Time_min"].min()) - 1, float(work["Time_min"].max()) + 1)
_xlo, _xhi = ax.get_xlim()

if fit_ylim is not None:
    ax.set_ylim(*fit_ylim)
else:
    _lo = float(work["Normalized_Current"].min())
    _hi = float(work["Normalized_Current"].max())
    for f in fits:   # include each curve only over the x-range actually shown
        _t = np.linspace(max(_xlo - f["t_offset"], 0.0),
                         max(_xhi - f["t_offset"], 0.0), 200)
        _c = f["model"](_t, *f["popt"])
        _lo, _hi = min(_lo, float(np.min(_c))), max(_hi, float(np.max(_c)))
    ax.set_ylim(_lo - 0.1, _hi + 0.15)

ax.legend(loc="upper left", fontsize=10)
ax.grid(which="major", linestyle="-", alpha=0.5)
ax.grid(which="minor", linestyle="--", alpha=0.2)

_lines = [f"Peak record: _{_pid} ({peak_current:.0f} pA)"]
for f in fits:
    _lines.append(f"{f['name']} fit: records _{f['records'][0]}-_{f['records'][-1]} "
                  f"| bounds {f['pnames']}: {list(f['bounds'][0])} to {list(f['bounds'][1])}")
if _fit_excl:
    _lines.append("Excluded from fits: " + ", ".join("_" + r for r in _fit_excl))
if any_pinned:
    _lines.append("!! a fitted parameter is sitting on a bound - see the console")
elif warnings_:
    _lines.append("!! see the console for fit warnings")

# Reserve room below the axes for the tick labels, the x-label, then the caption.
_bottom = 0.14 + 0.032 * len(_lines)
plt.subplots_adjust(bottom=_bottom)
plt.figtext(0.5, _bottom - 0.10, "\n".join(_lines), ha="center", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="whitesmoke",
                      edgecolor="gray", alpha=0.9))

if save_plot:
    plt.savefig(output_plot_path, dpi=300)
    print(f"Final plot saved to: {output_plot_path}")
plt.show()
