A queued plan that reads far more than it writes, such as a full-ring ORM, is
surveyed to its last write, so its write authorization covers every channel it
moves instead of stopping short and growing with each channel it missed.
A replacement write authorization for a value or channel the first one missed
now carries the steps still unspent instead of adding half the old budget each
time, so repeated misses no longer push a run past the authorization limit.
The orm plan reads every corrector and BPM of a point in one read, so a
full-ring sweep spends its time on the machine rather than on per-device
plan overhead.
