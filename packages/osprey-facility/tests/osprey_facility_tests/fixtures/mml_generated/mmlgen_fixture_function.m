function v = mmlgen_fixture_function()
%MMLGEN_FIXTURE_FUNCTION A function and its local function read through mmlgen_value.
v = mmlgen_value('fixture', 'gain') + local_read();
end

function v = local_read()
mmlgen_value fixture offset
v = ans; %#ok<NOANS>
end
