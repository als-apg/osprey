**Breaking change:** The archive manifest field `seeded_at` is now
`generated_until`, and `FingerprintComparison.seeded_at` is
`FingerprintComparison.generated_until`; a manifest that states only
`seeded_at` compares as a mismatch.
