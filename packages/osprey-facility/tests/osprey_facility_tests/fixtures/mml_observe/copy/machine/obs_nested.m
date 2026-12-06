function obs_nested
% A nested try: the inner error is caught by the inner try, the error its
% catch raises by the outer one.
try
    try
        error('obs:inner', 'inner');
    catch
        error('obs:outer', 'outer');
    end
catch
end
end
