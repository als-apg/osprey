An `injection` model may state the channels that block a stage as `inputs`:
`engine: {stage: <index>, blocked_while: <label>}`. A shot that starts while
such a channel reads that value passes no charge through the stage, so the
stage and everything behind it read none and the stored current does not rise.
