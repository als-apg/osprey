function obs_stub_catch
% A stub that catches its own error.
try
    error('obs:stubown', 'raised and caught in a stub');
catch
end
end
