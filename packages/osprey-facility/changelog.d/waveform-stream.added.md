A seed may state `stream` on a waveform channel (`rate_hz`, and optionally the
bool channel `enable`) and `counts` on an int channel. The build refuses a
`rate_hz` above 2 on a waveform of more than 100,000 elements.
