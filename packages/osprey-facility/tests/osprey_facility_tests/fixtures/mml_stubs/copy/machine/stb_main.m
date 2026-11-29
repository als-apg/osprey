function stb_main
% The main session's entry: every case that does not end the session.
stb_ao();
stb_setpath();
stb_write();
stb_reads();
stb_catch();
stb_secret();
stb_ask();
stb_unanswered();
end
