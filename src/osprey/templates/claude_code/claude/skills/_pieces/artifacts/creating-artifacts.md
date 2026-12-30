## Creating Artifacts

Two ways in, chosen by where the thing you are saving lives.

### A live Python object — `save_artifact()` inside `execute`

DataFrames, dicts of computed numbers: anything that exists only in
the running process. `save_artifact(obj, title, description)` is a function
in the exec namespace; it serializes the object, detecting the type from the
object itself:

```python
# DataFrame table
save_artifact(df.describe(), title="BPM Statistics")

# Computed results as JSON — a dict saves as json
save_artifact({"tune_x": 0.21, "tune_y": 0.31}, title="Tunes",
              artifact_type="json")
```

`artifact_type=` overrides the detected type; the gallery groups the artifact
by what it is. Results computed in code are saved from that code — never copied
into a tool call afterwards.

### A file on disk, or text you already have — `artifact_register` MCP tool

Screenshots, a CSV or PDF a tool left on disk, a markdown summary written in
your reply. Nothing is serialized; the content is stored as given:

- `file_path` — register a file already in the project, the agent data or the
  temporary folder; env files are refused
- `content` + `content_type` — store literal text; `content_type` is required
  and is one of `markdown`, `html`, `text`, `json`

`artifact_register` never runs Python and cannot take a live object.

### What a chat conversation receives

A chat reply carries your text and the artifacts you made for the person:
plots, documents, `save_artifact()` files and what `artifact_register` stores.
What a tool stored for you to read (an archived series, a large channel reading
and its picture, a screenshot) is not posted. To send a stored picture,
register its image file with `artifact_register(file_path=...)`. To send data,
write it to a CSV file in `execute` and register that file; a registered JSON
file arrives as a picture of its text, not as data.
