A CANOPY screenshot is taken once the screen is drawn. The first screenshot
after the tool's browser started, and screenshots on a busy host, could come
back as an empty page reported as connected, because the tool waited for the
channel connection alone. It now waits for the screen's document, its parts and
the first value of every channel, and its answer carries `rendered`: when the
wait ran out the agent is told the image is incomplete and to ask again.
