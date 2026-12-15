The run export's CSV spells every number as the Results panel's own CSV
export does (`2`, not `2.0`; `1e+21`, not `1e21`), so a run's CSV reads the
same whichever button produced it. An integer keeps every digit.
