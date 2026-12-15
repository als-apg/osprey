function obs_loop
% Two caught errors in a loop, by a named catch; the second message is masked.
texts = {'first pass', 'key zz-observe-fake-71 in the message'};
for k = 1:2
    try
        error('obs:loop', '%s', texts{k});
    catch err %#ok<NASGU>
    end
end
end
