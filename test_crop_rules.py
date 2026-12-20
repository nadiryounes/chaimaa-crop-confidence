"""Synthetic boundary and clipping checks. No real mammograms."""
import numpy as np
from crop_rules import controls, multiplier, get_fixed_roi

assert [multiplier(x) for x in [0,.4,.40001,.7,.70001,1]] == [5,5,3,3,2,2]
assert controls('fixed_x2',.1) == (2,(0.,0.,0.))
assert controls('adaptive',.1) == (5,(0.,0.,0.))
assert controls('fixed_x2_band',.1) == (2,(0.,0.,1.))
assert controls('adaptive_band',.1) == (5,(0.,0.,1.))
image=np.arange(512*512).reshape(512,512)
assert np.array_equal(get_fixed_roi(image,(100,100,110,110),2),image[85:125,85:125])
assert np.array_equal(get_fixed_roi(image,(0,0,10,10),2),image[:25,:25])
assert get_fixed_roi(image,(0,0,4,4),2) is image
print('Synthetic crop rule checks passed.')
