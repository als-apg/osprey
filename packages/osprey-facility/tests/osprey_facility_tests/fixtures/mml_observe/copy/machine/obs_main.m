function obs_main
% The main session's entry: every case that does not end the session.
obs_loop();
obs_nested();
obs_undefined();
obs_catch_generic();
obs_catch_stub();
obs_stub_catches();
obs_fallback();
obs_record();
obs_gen_set(1, 'two');
end
