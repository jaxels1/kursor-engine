# Release checklist

For each version, publish the standalone UCI engine and its portable ZIP here. Verify public visibility and stage only engine files. Keep desktop builds and desktop integration code in the separate private repository. Never upload personal configuration or credentials. Leave main unchanged for alpha builds and use a prerelease tag.

Build an arm64 directory distribution from a clean Python environment with the pinned engine dependencies and PyInstaller. Bundle the Stockfish executable at the root of the frozen resource directory, the six NPZ files and both JSON profiles. Ship the complete directory, preserving executable bits and symlinks. Include sources, license notices and matching Stockfish build references. Check signing, extract to a fresh directory, run without Python or Stockfish on PATH, and exercise UCI readiness, restricted moves, and play. Publish checksums with each release. Name every additional platform explicitly and test it on that platform.
