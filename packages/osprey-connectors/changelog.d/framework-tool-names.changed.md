**Breaking change:** the `short_name` keyword of `write_target_for_tool` is
removed. The function now recognises a framework tool only under the render's
`framework_prefixes`, so an application or facility tool named `execute` or
like a queue tool is placed as its own server's write.
