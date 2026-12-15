#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CalculateErev.py - reversal potentials from whole-cell current-voltage data.

Author:   Antony Lurie (Stephen G. Brohawn Lab, University of California,
          Berkeley). Written with the assistance of Google Gemini 3.1 Pro and
          Claude Opus 5 (Anthropic).
Used in:  Lurie A. et al., "Inhibitor-bound LRRC8A:C volume-regulated anion
          channel structures suggest a lipid-dependent mechanism for channel
          block" (LRRC8A:C VRAC whole-cell recordings).
License:  GNU General Public License v3.0 (see LICENSE).

PURPOSE
    Calculates the reversal potential (Erev, the voltage at which the current is
    0 pA) of one or more current-voltage (I-V) relationships, e.g. the isotonic,
    hypotonic, hypotonic + DCPIB and washout records of a single cell.

INPUT
    Paste a tab- or space-separated block (e.g. copied straight from Excel) into
    `raw_data` below:
        column 1      command voltage (mV), one row per voltage step
        columns 2..N  mean current (pA) at each step, one column per record
    No header row. Voltage rows must be in ascending order.

METHOD
    For each record, the script finds the first pair of adjacent voltage steps
    between which the current changes sign, and linearly interpolates between
    those two points to the 0 pA crossing:
        m    = (I2 - I1) / (V2 - V1)
        Erev = V1 - I1 / m
    A record whose current never changes sign is reported as "NaN".

OUTPUT
    Erev for each record (mV, 2 decimals) printed to the console, followed by a
    single tab-separated row that can be pasted back into Excel.

EXAMPLE
    `raw_data` is pre-filled with example data so the script runs as-is: 
    Column 1: voltage steps (-100 to +100 mV in 20 mV steps)
    Columns 2-5: mean current over each voltage step
    Expected output:
        -16.50    8.43    -4.15    8.36
    Replace the example block with your own data.

REQUIREMENTS
    Python 3 and NumPy.
"""
import numpy as np
import io

# 1. Paste your Excel data between the triple quotes below
#    (the block below is the example data described in the header)
raw_data = """
-100	-160.3665619	-16466.35547	-184.4821014	-19520.16797
-80	-115.8961639	-13746.78516	-155.3862	-17205.82031
-60	-78.57694244	-10999.8418	-108.1053543	-13425.29395
-40	-41.99608231	-8016.191895	-68.90753174	-9663.713867
-20	-6.468995571	-4856.058105	-29.24570847	-5741.512207
0	30.53097916	-1495.207642	7.653150558	-1733.151001
20	69.3473587	2051.020264	47.14326096	2411.003418
40	114.178421	5786.390137	95.21117401	6699.553223
60	160.8318939	9694.410156	153.8731537	11144.30762
80	195.6292114	13756.50293	216.2034607	15738.06152
100	200.04422	17929.15234	282.4659119	18659.36523
"""

# Load the data
data = np.loadtxt(io.StringIO(raw_data.strip()))
voltages = data[:, 0]
num_records = data.shape[1] - 1

print("Calculated Metrics:")
print("-" * 55)

# Setup empty list for the final Excel row
excel_output_vrev = []

# Loop through each record
for i in range(1, num_records + 1):
    currents = data[:, i]

    # --- REVERSAL POTENTIAL ---
    crossings = np.where(np.diff(np.sign(currents)))[0]

    if len(crossings) == 0:
        v_rev_str = "NaN"
        print(f"Record {i}:\t Vrev: No crossing")
    else:
        idx = crossings[0]
        V1, V2 = voltages[idx], voltages[idx+1]
        I1, I2 = currents[idx], currents[idx+1]

        m = (I2 - I1) / (V2 - V1)
        v_rev = V1 - (I1 / m)
        v_rev_str = f"{v_rev:.2f}"
        print(f"Record {i}:\t Vrev: {v_rev_str} mV")

    excel_output_vrev.append(v_rev_str)

# Print the final copy-pasteable row
print("\n" + "=" * 55)
print("Excel-Ready Row: Reversal Potentials (mV):")
print("\t".join(excel_output_vrev))
