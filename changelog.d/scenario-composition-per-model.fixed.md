- **Scenarios of two models that each hold a variable of one name compose.** The
  composition rule compared fault writes by variable name alone, so `osprey sim
  apply` refused, and a simulator served as `nominal`, a set in which one scenario
  wrote a variable in one model and another wrote the variable of that name in
  another model, although the engine applies each write to its own model. A fault
  write is now a target of its model. Two scenarios that write one variable of one
  model are refused as before, and the refusal and the `scenario-overlap` log record
  (`target_model`) name the model.
