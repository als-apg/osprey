A test run removes the `osprey-tests-*` temporary roots that earlier red or
killed runs left behind, once they have not changed for 3 days.
`OSPREY_TEST_ROOT_KEEP_DAYS` sets another number of days, and `0` keeps them all.
