"""Variate roles. A task is a group of C variates; each has one role."""

PAD = 0      # padding variate: ignored everywhere
TARGET = 1   # forecast; causal in time
PAST = 2     # past-only covariate; causal in time, never scored
FUTURE = 3   # known-future covariate (calendar, solar); bidirectional in time

NAMES = {PAD: "pad", TARGET: "target", PAST: "past", FUTURE: "future"}
