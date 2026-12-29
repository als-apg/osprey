## Multi-Phase Research Strategy

### Phase 1: Search
- **Start with keyword search** for known terms and specific phrases
- **Broaden with semantic search** to catch conceptually related entries
- **Add hybrid search**: if `capabilities().search_modes` includes `hybrid`,
  run `hybrid_search` for questions where a known term and a fuzzy description
  matter at once, or that are about a picture; otherwise skip it silently
