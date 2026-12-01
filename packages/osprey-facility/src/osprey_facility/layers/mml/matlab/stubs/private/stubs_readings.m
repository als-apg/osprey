function map = stubs_readings(list)
%STUBS_READINGS The reading table of a list of {channel, value}.
%
%   MAP = STUBS_READINGS(LIST) returns a new channel -> value map of LIST, a
%   decoded JSON list of {channel, value} (a struct array, a cell of structs
%   or empty). A later row of a channel replaces an earlier one. An item that
%   is no {channel, value} with a text channel is an error (mml_stub:config).

map = containers.Map('KeyType', 'char', 'ValueType', 'any');
if isempty(list)
    return
end
if isstruct(list)
    list = num2cell(reshape(list, 1, []));
end
if ~iscell(list)
    error('mml_stub:config', 'the readings are a list of {channel, value}, not a %s', class(list));
end
for k = 1:numel(list)
    item = list{k};
    if ~isstruct(item) || ~isscalar(item) || ~all(isfield(item, {'channel', 'value'})) ...
            || ~ischar(item.channel) || isempty(item.channel)
        error('mml_stub:config', 'reading %d is no {channel, value}', k);
    end
    map(item.channel) = item.value;
end
end
