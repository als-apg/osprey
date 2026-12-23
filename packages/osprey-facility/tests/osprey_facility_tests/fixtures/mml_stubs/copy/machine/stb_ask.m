function stb_ask
% Prompts answered by the condition, and their answers written out.
button = questdlg('Go on?', 'Step', 'Proceed', 'Stop', 'Stop');
choice = menu('Pick one', 'x', 'y', 'z');
[index, picked] = listdlg('ListString', {'a', 'b'});
fields = inputdlg({'Gain', 'Bias'}, 'Set', 1, {'2', '3'});
stb_setpv('SYN:Answers', {button, choice, index, picked, fields});
end
