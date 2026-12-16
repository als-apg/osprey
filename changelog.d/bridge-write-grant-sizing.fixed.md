A queued plan that reads far more than it writes, such as a full-ring ORM, is
surveyed to its last write, so its write authorization covers every channel it
moves instead of stopping short and growing with each channel it missed.
