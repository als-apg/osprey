A tool-call argument an open model sends in the wrong JSON type, such as a
number where the tool asks for a string, is converted to the tool's type when
nothing is lost, so the tool no longer refuses the call.
