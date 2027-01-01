**Breaking change:** An application's call is refused when any item of its
display lines is a list or a mapping; before, items after the 20th were
ignored. The approval card never cuts the lines: it shows up to 500 of them,
and where there are more, or one is over 200 characters, it shows none and
says so.

Upgrade entry: deployment/061-display-lines-whole
