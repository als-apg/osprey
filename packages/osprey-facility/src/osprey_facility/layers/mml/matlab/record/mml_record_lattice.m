function session = mml_record_lattice(out, mode, maskTable, lattice)
%MML_RECORD_LATTICE Record the lattice at a record point.
%
%   SESSION = MML_RECORD_LATTICE(OUT, MODE, MASKTABLE, LATTICE) writes the
%   typed record of LATTICE (the AT lattice the record point names, a cell
%   of element structs, in full) to the file OUT. The record is one 1x1
%   struct with the fields
%
%     session   MODE (the mode key, a char row) and date (the recording
%               date, UTC, yyyy-MM-ddTHH:mm:ssZ);
%     lattice   LATTICE as it is, every element and field in order.
%
%   Every input is an argument: OUT the output file, MODE the mode key,
%   MASKTABLE the path of the mask table, LATTICE the value. Texts holding
%   a secret of the mask table are masked as MML_RECORD_DATAFILE says. It
%   returns the session section. Errors as MML_RECORD_STATE.
%
%   See also MML_RECORD_STATE, MML_RECORD_DATAFILE.

if ~ischar(mode) || size(mode, 1) ~= 1
    error('mml_record:argument', 'the mode key must be a char row');
end
table = state_mask_table(maskTable);
session = struct('mode', mode, 'date', state_date());
value = struct('session', [], 'lattice', []);
value.session = session;
value.lattice = lattice;
state_finish(out, value, table);
end
