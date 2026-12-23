
## When to use which search

- **Keyword first** for known terms, channel names, identifiers, exact phrases.
- **Broaden with semantic** when the user's wording may not match the entry's
  vocabulary (e.g. "beam loss" vs "lost beam" vs "trip").
- **Hybrid** when both matter at once — a known term plus a fuzzy
  description — and `capabilities().search_modes` includes hybrid.
