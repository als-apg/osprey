  idx = [i for i, el in enumerate(lattice) if el.FamName == "BPM03"]
  ```

  Here `lattice` is whichever deck you loaded; a 4D copy of it carries the same
  elements at the same indices.
