The pinned Claude Code CLI moves to 2.1.355, the build line that knows Claude
Opus 5.6 and Sonnet 5.6. Generated projects and the dispatch worker image use
it; the worker picks it up when its image is rebuilt. An existing project
follows when it is re-rendered, or when its `claude_code.cli_version` is set to
the new version.
