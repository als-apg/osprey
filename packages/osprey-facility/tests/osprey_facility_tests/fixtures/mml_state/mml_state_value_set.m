function [names, values] = mml_state_value_set()
%MML_STATE_VALUE_SET The codec tests' value set as MATLAB values, in its order.
%
%   [NAMES, VALUES] = MML_STATE_VALUE_SET() returns the value set of
%   test_mml_record.py (VALUE_SET) in the MATLAB form of
%   mml_record_selftest.m: every recordable class once. The state
%   self-test saves it as a synthetic MAT file. It needs the class AccObj
%   of fixtures/mml_record on the path.
d = @(hex) typecast(hex, 'double');
names = {};
values = {};
add('double_row', [1, d(0x8000000000000000u64), 0.5, Inf, -Inf]);
add('double_nan', d([0x7FF8000000000000u64, 0x7FF8000000000001u64, 0x7FF0000000000001u64]));
add('single_row', [single(1), typecast(0x80000000u32, 'single'), single(3.25)]);
add('single_nan', typecast([0x7FC00000u32, 0x7FC00001u32], 'single'));
add('int8', int8([-128, -1, 0, 127]));
add('uint8', uint8([0, 255]));
add('int16', int16([-32768, 32767]));
add('uint16', uint16([0, 65535]));
add('int32', [intmin('int32'), intmax('int32')]);
add('uint32', [uint32(0), intmax('uint32')]);
add('int64', [intmin('int64'), intmax('int64')]);
add('uint64', [uint64(0), intmax('uint64')]);
add('logical', logical([1, 0; 0, 1]));
add('complex_double', complex([1, d(0x8000000000000000u64)], [2, -1]));
add('complex_zero_imag', complex(1, 0));
add('complex_int16', complex(int16([1, -1]), int16([-32768, 2])));
[i, j, k] = ndgrid(0:1, 0:2, 0:3);
add('nd_double', i * 12 + j * 4 + k);
add('sparse_double', sparse([2, 1, 3], [1, 3, 3], [5, d(0x8000000000000001u64), 7], 3, 4));
add('sparse_complex', sparse(1, 2, complex(1, -1), 2, 2));
add('sparse_logical', sparse(logical([1, 0; 0, 1])));
add('sparse_empty', sparse(0, 0));
add('char_row', 'Monitor');
add('char_padded', ['ab '; 'cde']);
add('char_nd', cat(3, 'ab', 'cd'));
add('char_non_ascii', char([233, 32, 34, 113, 34, 32, 92, 32, 9, 10, 0, 32, ...
    55357, 56832, 32, 55296]));
add('char_empty_0x0', char(zeros(0, 0)));
add('char_empty_1x0', char(zeros(1, 0)));
add('char_empty_3x0', char(zeros(3, 0)));
s = ["x", "", "", string(char([55357, 56832]))];
s(3) = missing;
add('string', s);
add('string_empty', strings(0, 0));
add('handle', @sin);
add('name', 'sin');
add('anonymous', captured_function(2));
add('struct_ordered', struct('b', 1, 'a', 'x'));
add('struct_array', struct('Name', {'one', 'two'}, 'Value', {1, 2}));
add('struct_empty', struct('a', {}, 'b', {}));
add('struct_no_fields', struct());
add('cell', {'a'; {3}});
add('cell_empty', cell(0, 3));
m = containers.Map('KeyType', 'char', 'ValueType', 'any');
m('alpha') = 1;
m('beta') = 'b';
add('map_char', m);
m = containers.Map('KeyType', 'double', 'ValueType', 'double');
m(1) = 10;
m(2.5) = 20;
add('map_double', m);
add('map_empty', containers.Map('KeyType', 'char', 'ValueType', 'any'));
t = datetime([1.7e9, NaN, Inf], 'ConvertFrom', 'posixtime', 'TimeZone', 'UTC') ...
    + seconds([0.125, 0, 0]);
t.Format = 'yyyy-MM-dd HH:mm:ss.SSS';
add('datetime', t);
e = datetime.empty(0, 0);
e.Format = 'dd-MMM-uuuu HH:mm:ss';
add('datetime_empty', e);
add('object', AccObj('BPM', 3));
add('credential', mml_record_credential('site-01'));

    function add(name, value)
        names{end + 1} = name;
        values{end + 1} = value;
    end
end

function h = captured_function(k)
h = @(x)x+k;
end
