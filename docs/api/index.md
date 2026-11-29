# API reference

This reference is generated from the docstrings of the code. For how to use these classes, read {doc}`../api-usage`.

```{toctree}
:maxdepth: 1

tagger
cli
pipeline
models
engines
utils
```

| Page | Content |
|---|---|
| {doc}`tagger` | The taggers: `ExtensibleTagger` (the base), `CompositeTagger`, `SpacyTagger`, and the backends |
| {doc}`engines` | The engines: PaPie 1.0 (`papie:`), Sôtêr (`soter:`), and the wrappers of the models of Hugging Face |
| {doc}`cli` | `get_tagger`, `get_pipeline`, `tag_file`... the functions behind the command |
| {doc}`pipeline` | Iterators, tokenizers, processors, disambiguators, formatters |
| {doc}`models` | The table of the models, and the processes of the families of languages |
| {doc}`utils` | `Metadata`, `File`, `ObjectCreator`, and the fake tagger for tests |
