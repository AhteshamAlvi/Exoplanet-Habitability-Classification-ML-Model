"""Class names shown in figures, tables and reports.

P_HABITABLE 1 and 2 are PHL's conservative and optimistic samples of potentially
habitable planets (https://phl.upr.edu/hwc/data). In this dataset they differ by
size, not by temperature.

utils.constants.CLASS_NAMES and the metric suffixes (f1_meso, f1_psychro) still use
the earlier names: constants.py is part of the results compatibility hash, and the
suffixes are column names in saved files. Display code imports from here instead.
"""
DISPLAY_NAMES = ["Non-Habitable", "Conservative", "Optimistic"]
