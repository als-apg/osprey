**Breaking change:** The profile key that deploys a stand-in simulator beside
a live target is `virtual_accelerator.standin` (was `live_standin`); a profile
file or `--set` pair that still states `live_standin` is refused with a message
naming the file and `standin`, and `osprey init --revalidate` renames the key.
