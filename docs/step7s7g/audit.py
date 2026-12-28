"""Show route controls separately. Inspect the rendered evidence at each ownership probe."""
from compare import load,read
import sys
for arm in sys.argv[1:]:
    for name,case in read(arm+'-check').items():
        print(arm,name,[(r,a) for _,a,r,_ in case])
