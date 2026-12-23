The registry loads the built-in connectors through the connectors package's
public `BuiltinConnector.load()` instead of importing their private modules by
path, and the extension-type loader asks `default_config_path()` whether a
default config is primed instead of reading a private module global.
A registration whose loader returns a class other than the one its module path
and class name describe is refused by name instead of registering that class.
