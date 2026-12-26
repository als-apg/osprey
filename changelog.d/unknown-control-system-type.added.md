`osprey validate` and `osprey build` warn when `control_system.type` names no
connector OSPREY knows. The warning lists the known names; a name that an
application of the deployment registers is fine, and a dotted class path is
not warned about.
