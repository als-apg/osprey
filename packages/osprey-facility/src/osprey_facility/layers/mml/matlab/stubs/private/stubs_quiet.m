function armed = stubs_quiet(armed)
%STUBS_QUIET Hold the observer's 'caught error' stop while the stand-ins work.
%
%   ARMED = STUBS_QUIET() clears 'dbstop if caught error' when it is set and
%   says whether it was. STUBS_QUIET(ARMED) sets it again when ARMED is true.
%
%   An error raised and caught inside MATLAB's own functions while a
%   stand-in works is no event of the observed program, so the observer must
%   not stop on it. A stand-in sets the stop again before it raises its own
%   error, so the observer sees that one at the stand-in's raising line.

if nargin == 0
    st = dbstatus;
    armed = any(strcmp({st.cond}, 'caught error'));
    if armed
        dbclear('if', 'caught error');
    end
elseif armed
    dbstop('if', 'caught error');
end
end
