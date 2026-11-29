"""
GEV analysis of SST projections (MEDCORDEX) using trendCIPercentile transformation.
Produces only the annual-maxima + GEV return levels plot on the original series.

Python port following exampleGenerateSeriesEVAGraphs_trendLinear.py structure,
adapted for CSV input and single-plot output.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for testing
import matplotlib.pyplot as plt
from datetime import datetime
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tsEva import (
    tsEvaNonStationary,
    tsPlotSeriesYearMaxGEVRetLevFromAnalysisObj,
    datetime_to_datenum,
)

# ---------------------------------------------------------------------------
# Load data — SST from MEDCORDEX projections
# ---------------------------------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
data_file = os.path.join(script_dir, "data", "timeAndSeries_SST_medcordex.csv")
data = pd.read_csv(data_file, skiprows=1)  # skip header row (time, SST)

# Parse ISO dates and convert to tsEva datenum convention
dates = pd.to_datetime(data.iloc[:, 0])
sst_values = data.iloc[:, 1].values.astype(float)
dt_objs = dates.tolist()  # list of Python datetime objects (stable across pandas versions)
datenums = np.array([datetime_to_datenum(dt) for dt in dt_objs])
timeAndSeries = np.column_stack((datenums, sst_values))

seriesDescr = 'SST MEDCORDEX'
extremesRange = [14.0, 28.0]

timeWindow = 365.25 * 50  # 50 years — appropriate for SST seasonal cycle
minPeakDistanceInDays = 14
ciPercentile = 99

axisFontSize = 20
labelFontSize = 24
titleFontSize = 26

# Preparing xticks (every 2 years across the full range)
years = np.arange(1980, 2031, 2)
dts = [datetime(int(y), 1, 1) for y in years]
tickTmStmp = [datetime_to_datenum(dt) for dt in dts]

# ---------------------------------------------------------------------------
# Run non-stationary EVA with trendCIPercentile transformation — GEV only
# ---------------------------------------------------------------------------
print('trendCIpercentile statistics (transformation + eva + backtransformation)')
nonStatEvaParams, statTransfData, isValid = tsEvaNonStationary(
    timeAndSeries, timeWindow,
    transfType='trendCIPercentile',
    ciPercentile=ciPercentile,
    minPeakDistanceInDays=minPeakDistanceInDays,
    evdType=['GEV'],
)

if not isValid:
    print("EVA failed — isValid=False")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Series + annual maxima + time-varying GEV return levels
# ---------------------------------------------------------------------------
print('  plotting annual maxima and GEV return levels on original series')
hndl = tsPlotSeriesYearMaxGEVRetLevFromAnalysisObj(
    nonStatEvaParams, statTransfData,
    ylabel='SST (°C)', dateformat='%y',
)
plt.title('GEV return levels — SST MEDCORDEX', fontsize=titleFontSize)
plt.savefig('YearMaxGEVReturnLevels_SST_Medcordex.png')
plt.show()

print('Done.')
