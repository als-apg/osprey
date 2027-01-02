A turn-on or an approval of a program's writes counts only on the view it was made
on. After a stop, or a switch to another target, the web terminal and ``osprey
write-authorization approve`` refuse a click on an older page or review and ask you
to look again. The approval card also refuses when the program has changed its
request since the card was read. A stop is never refused. A page that was open
during the update must be reloaded before it can turn writes on. In
``/api/terminal/posture``, ``view_id`` replaces ``switch_epoch`` and ``epoch``.
