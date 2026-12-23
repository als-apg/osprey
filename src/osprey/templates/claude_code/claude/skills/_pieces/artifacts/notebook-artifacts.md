## Notebook Artifacts

Every `execute` call automatically creates a Jupyter notebook artifact
containing the code, stdout, and stderr. These notebooks appear in the gallery
and can be viewed with rendered HTML formatting.

- **Auto-created:** Every execution is saved as a `.ipynb` notebook artifact
- **Approval preview:** When approval is required, the code is saved as an
  *Approval preview* notebook and linked from the approval prompt so the
  operator can read the exact code before deciding. The approval itself is the terminal permission
  prompt; the gallery has no approve control, so never direct the operator to
  look for one there
- **Editable:** Use `NotebookEdit` to modify notebook cells in the `artifacts/`
  directory under the agent-data root (`agent_data.base_dir` in config.yml) —
  the gallery re-renders automatically
