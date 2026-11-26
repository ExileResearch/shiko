# Embeddings and indexes

Dense retrieval is core, not an optional backend. Every canonical memory gets:

- a row in `memory_fts` (FTS5) over its current revision, and
- a packed float32 vector in `memory_vectors`, tagged with the encoder's model
  id, dimension and version.

Canonical ids never change when a model changes. Rebuilding is `rebuild_vectors()`;
old model versions remain queryable until pruned.

## Encoders

| Provider | When | Dependency |
| --- | --- | --- |
| `hash` | Tests, offline installs, degraded fallback | none (stdlib) |
| `fastembed` | Normal deployment | `shiko-memory[embeddings]` |
| `none` | Capture/lexical-only deployment | none |

`hash` is a deterministic hashed bag of words. It is useful for plumbing and
diagonal testing, but it is lexical, not semantic. Use MiniLM for real recall.

```sh
pip install "shiko-memory[embeddings]"
export SHIKO_EMBEDDER=fastembed
export SHIKO_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

MiniLM is 384-dimensional and runs comfortably on CPU; the 4 GB Maxwell GPU is
not required. The model is fetched from Hugging Face on first use and cached.

## What is stored

```
memory_vectors(
  memory_id, kind, model_id, dim, version, vector BLOB, checksum, created_at
)
memory_fts(memory_id UNINDEXED, content)
```

The checksum makes a rebuild comparable. A vector is derived state: deleting
`memory_vectors` loses no memory, and `rebuild_vectors()` restores it.

## Search

```python
engine.semantic_search("How heavy is the camera for the wrist?")
engine.keyword_search("M2000")
engine.hybrid_search("M2000 wrist")   # RRF over canonical ids
engine.vector_stats()
```

`hybrid_search` fuses both rankings with reciprocal rank fusion and returns each
memory id once. This is the substrate the associative recall pipeline (4.4)
builds on.

## Degradation

A missing encoder is visible. `vector_stats()["provider"]` is `None`, a failed
index write emits `vector.index_failed`, and capture plus lexical search keep
working. An empty semantic result from a missing encoder is never reported as
"nothing matched".
