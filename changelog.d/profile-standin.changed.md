**Breaking change:** The profile key that deploys a stand-in simulator beside
a live target is `virtual_accelerator.standin` (was `live_standin`); a profile
file or `--set` pair that still states `live_standin` is refused with a message
naming the file and `standin`. `osprey upgrade` renames the key (entry
`012-live-standin-to-standin`); a file that states both names is left to you
(entry `024-live-standin-to-standin-by-hand`).

Upgrade entry: deployment/012-live-standin-to-standin, deployment/024-live-standin-to-standin-by-hand
