# Akustia architecture

Akustia is a local Mymio Live extension for making tracks, generating singing performances, and replacing a vocal in an existing mix. Its GitHub release contains the extension code. Model files and runtime dependencies are installed on request.

## Workflows

| Workflow | Inputs | Processing | Outputs |
| --- | --- | --- | --- |
| Create music | Style prompt, duration, optional lyrics, optional seed | Generate a track with ACE-Step. Instrumentals use the model's instrumental mode. Songs can include a singer described in the prompt. | Full mix |
| Create vocals | Lyrics and vocal direction, or a clean singing performance. Optionally choose a My Voices take for timbre. | Generate a guide song and isolate its singing, or use the supplied singing guide. For My Voices conversion, condition on the selected take while preserving the guide's pitch and timing. | Guide when generated, vocal stem, optional reference-conditioned vocal |
| Replace vocals | Original mix, then either a ready vocal stem or a My Voices target | Split the mix into backing and original singing. Convert the original singer's stem, or align an uploaded replacement to the backing. Remix with explicit vocal and backing gain and peak protection. | Original vocal, backing, replacement vocal, new mix |

A speaking reference supplies identity. The model needs an actual singing guide for rhythm, pitches and lyrics. Generated or imported audio remains on the computer during processing. Replacing vocals keeps the separated backing as the mix source. A separator can leave some vocal bleed, especially in harmonies or heavily reverberant recordings.

## Data flow and quality controls

1. Pick a task in Live. Akustia lists the exact engines it needs before submitting. A supplied clean vocal guide skips both music generation and separation. A supplied replacement stem skips voice conversion.
2. FFmpeg decodes uploads into 48 kHz stereo PCM, bounded to ten minutes and 200 MB per upload. The browser gets a local upload ID. For My Voices, Heart resolves the selected recording against the saved profile, checks that the take is still available, and blocks known multi-speaker or pending-review takes.
3. The queue runs setup or inference in order. Setup pins the code and model versions, validates file sizes and checksums, and uses isolated environments. Setup downloads come from GitHub and the model publishers. Inference uses the files already on disk.
4. Song planning preserves the caption and supplies arrangement codes. Short renders use at least 20 seconds of model context, or 30 seconds when generating a vocal stem. Music exports trim to the requested length and fade the cut. For generated vocals, Akustia checks the signal, separates the full guide, finds a sustained isolated vocal, and applies the same sample window to all stems. Conversion uses the recorded take captured when the job joined the queue and carries over the guide’s pitch and tempo.
5. Preserve the source track length when remixing. A supplied replacement starts at zero and is padded or trimmed to the source length. Check converted audio for invalid sample values before decoding it for the mix. Apply vocal and backing gain independently and limit peaks before encoding the final mix. Keep the original and converted stems available for listening and editing. A failed or cancelled render leaves no finished artifacts.

## Engines and compute

| Stage | Selected adapter | Reason |
| --- | --- | --- |
| Music and designed singing | ACE-Step 1.5 via the local `acestep.cpp` command-line workers | Source-reviewable GGML implementation with CPU and GPU options. Per-job workers can be stopped and release their memory before conversion begins. Use short previews on modest hardware. |
| Singing timbre | Seed-VC v1 44.1 kHz singing model | Zero-shot reference conditioning with pitch features and a length-preserving conversion path. The separate singing checkpoint is used with full precision on CPU. |
| Stem separation | Demucs htdemucs | Local two-stem vocal/backing output, with a usable already-separated stem path for uploads. |
| Audio IO and mix | Existing Mymio FFmpeg | Decode uploads into bounded PCM, normalize sample rates, preserve the original timeline by trimming or padding, mix, cap peak output, and produce downloadable audio. |

[ACE-Step service and hardware documentation](https://github.com/ACE-Music/acestep.cpp) · [Seed-VC runtime](https://github.com/Plachtaa/seed-vc) · [Seed-VC checkpoints](https://huggingface.co/Plachta/Seed-VC) · [Demucs](https://github.com/facebookresearch/demucs)

Use private runtime environments for model code. Reuse the existing FFmpeg binary and keep Mymio's speech packages and CUDA configuration intact. CPU remains available for separation and conversion. The managed Windows music runtime uses CPU. An external ACE-Step build can enable Vulkan or CUDA. Demucs and Seed-VC also accept CUDA with a compatible PyTorch environment. The host reports missing runtime, model, or decoder requirements before generation. First-run downloads can be large, especially the PyTorch stack and model weights.

## Extension boundary

- Mymio Heart owns the extension registry, local HTTP authorization, and looking up a My Voices profile and take. A job receives a copy of the exact authorized reference. It never sends the voice profile or reference to a model download endpoint.
- Akustia owns its control room, model adapters, job scheduler, processing pipeline and artifacts under its own local data directory. Install versioned sources through the existing GitHub checksum-verifying Extensions manager.
- Run one heavy job at a time in Akustia. Launch inference subprocesses with explicit input and output files. Do not hold the Live speech scheduler lock during music generation. Persist lifecycle state, restrict upload size and duration, and keep completed outputs independent of scratch files.
- A process restart marks interrupted work explicitly. Preview and download use opaque job and asset IDs. Executable paths, model endpoints and local filesystem paths are unavailable in normal browser job payloads. Raw input tracks and voice references stay private to the local instance.

## Host interface

| Endpoint | Responsibility |
| --- | --- |
| `GET /api/akustia/catalog` | Report local model readiness, upload limits, supported singing language codes and available My Voices takes. |
| `POST /api/akustia/uploads` | Validate and stage an audio file. |
| `GET /api/akustia/jobs` and `POST /api/akustia/jobs` | Read history and queue a render. The optional `language` field applies to generated singing only. Omit it or pass `auto` for model detection. |
| `POST /api/akustia/engines/{engine}/setup` | Download the selected runtime and weights in the local queue. |
| `POST /api/akustia/jobs/{id}/cancel` | Signal the worker to stop queued or active work. |
| `GET /api/akustia/jobs/{id}/assets/{name}` | Preview or download an artifact from a completed job. |

SQLite stores job status and audio metadata. The browser polls more frequently while work is active and polls less often when the queue is idle. A job stays visible through queued, running and terminal states with a current phase and progress when the engine reports it. Heavy inference subprocesses use reduced scheduling priority on Windows to leave headroom for Live.

## Delivery and verification

1. Add an extension-local worker contract with typed modes, consent confirmation for references and replacements, and local asset management.
2. Connect the three runtime adapters. Verify music responses, stem output, sample rates and mixed-track length. Check failed downloads, cancellation and unavailable hardware before a job can silently fail.
3. Build the desktop control room with ready states, progress, and preview/download for each artifact.
4. Exercise the API and all four creation paths in an isolated Mymio workspace. Run real FFmpeg decode and mixing tests. Give neural tests separate labels so fixture coverage does not imply a checkpoint ran on this computer.
5. Publish the GitHub ZIP and metadata and verify installation from the public release.
