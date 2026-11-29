function stb_unanswered
% Prompts with no answer to give: each stand-in's error is caught here.
try
    input('Value? ');
catch
end
try
    uiwait();
catch
end
end
