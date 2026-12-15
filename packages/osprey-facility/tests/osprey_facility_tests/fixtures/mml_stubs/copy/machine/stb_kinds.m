function stb_kinds
% The answer kinds of the second stage: second, item, sequence, panel, stop, and an unknown kind.
second = questdlg('Go on?', 'Step', 'Proceed', 'Skip', 'Proceed');
item = menu('Pick one', 'x', 'y', 'z');
[index, picked] = listdlg('ListString', {'a', 'b', 'c'});
again = cell(1, 3);
for k = 1:3
    again{k} = questdlg('Again?', 'Loop', 'Yes', 'No', 'Yes');
end
fig = figure('Visible', 'off');
gain = uicontrol(fig, 'Style', 'edit', 'Tag', 'GainEdit', 'String', '1');
speed = uicontrol(fig, 'Style', 'popupmenu', 'Tag', 'SpeedMenu', 'String', {'slow', 'fast'});
ramp = uicontrol(fig, 'Style', 'checkbox', 'Tag', 'RampBox', 'Value', 0);
uiwait(fig);
panel = {get(gain, 'String'), get(speed, 'Value'), get(ramp, 'Value')};
waitfor(ramp);
later = get(gain, 'String');
setappdata(fig, 'Running', 1);
uicontrol(fig, 'Style', 'pushbutton', 'Tag', 'StopButton', ...
    'Callback', @(h, ~) setappdata(ancestor(h, 'figure'), 'Running', 0));
passes = 0;
while getappdata(fig, 'Running') == 1 && passes < 10
    passes = passes + 1;
    pause(0.01);
end
drawnow;
delete(fig);
unknown = '';
try
    questdlg('Odd?', 'Odd', 'Yes', 'No', 'Yes');
catch err
    unknown = err.identifier;
end
stb_setpv('SYN:Kinds', {second, item, index, picked, again, panel, later, passes, unknown});
end
