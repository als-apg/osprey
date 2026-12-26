An application's approval prompt can name a call argument that is a list or a
mapping (`{{ input.values }}`). The card lists every entry under the prompt's
text, one per line; an argument nested deeper than a list of flat mappings, or
over 200 entries or 12,000 characters, refuses the call before anyone is asked.
