function obj = AccObj(family, index)
%ACCOBJ An old-style class for the record self-test: a family name and an index.
%   OBJ = ACCOBJ(FAMILY, INDEX) has the fields Family and Index, in that
%   order. ACCOBJ with no arguments is an empty family and index.
s.Family = '';
s.Index = [];
if nargin >= 1
    s.Family = family;
end
if nargin >= 2
    s.Index = index;
end
obj = class(s, 'AccObj');
end
