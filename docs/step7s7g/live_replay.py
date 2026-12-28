"""Recover exact operator input for replay in a separate copy of the phase."""
from compare import load
import sys
for row in load(sys.argv[1]):
    if row['event']=='input': print(row['user'])
print('/next')
