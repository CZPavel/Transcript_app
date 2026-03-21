# Provenance

This repository was created by extracting the transcript-related application from the original repository:

- source project: `CZPavel/sound-camera-payload-lab-byPJ`

The new repository intentionally keeps only the parts required to build, run, test, and evolve the transcript application.

Retained areas:

- transcript runtime modules
- transcript GUI and helper entrypoints
- transcript tests
- build scripts and PyInstaller spec
- transcript-specific documentation

Intentionally excluded:

- preview / payload visualization runtime
- unrelated audio rendering code
- transcript outputs and local run logs
- caches, venvs, build artifacts, and local machine configuration

