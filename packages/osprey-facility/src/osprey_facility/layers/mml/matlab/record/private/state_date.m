function text = state_date()
%STATE_DATE The recording date: now, UTC, as yyyy-MM-ddTHH:mm:ssZ.

text = char(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z'''));
end
