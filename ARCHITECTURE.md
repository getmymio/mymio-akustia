# Akustia architecture

Akustia is a local Mymio Live extension for making tracks, generating singing performances, and replacing a vocal in an existing mix. Its GitHub release contains the extension code. Model files and runtime dependencies are installed on request.

## Workflows

| Workflow | Inputs | Processing | Outputs |
| --- | --- | --- | --- |
| Create music | Style prompt, duration, optional lyrics, optional seed | Generate a track with ACE-Step. Instrumentals use the model's instrumental mode. Songs can include a singer described in the prompt. | Full mix |
| Create vocals | Lyrics and vocal direction, or a clean singing performance. Optionally choose a My Voices take for timbre. | Generate a guide song and isolate its singing, or use the supplied singing guide. For My Voices conversion, condition on the selected take while preserving the guide's pitch and timing. | Guide when generated, vocal stem, optional reference-conditioned vocal |
| Replace vocals | Original mix, then either a ready vocal stem or a My Voices target | Split the mix into backing and original singing. Clean the singing guide, convert the vocal and apply a light finish, or align an uploaded replacement. Remix with independent vocal and backing gain and peak protection. | Original vocal, backing, replacement vocal, new mix |

A speaking reference supplies identity. The model needs an actual singing guide for rhythm, pitches and lyrics. Generated or imported audio remains on the computer during processing. Replacing vocals keeps the separated backing as the mix source. A separator can leave some vocal bleed, especially in harmonies or heavily reverberant recordings.

## Data flow and quality controls

1. Pick a task in Live. Akustia lists the exact engines it needs before submitting. A supplied clean vocal guide skips both music generation and separation. A supplied replacement stem skips voice conversion.
2. FFmpeg decodes uploads into 48 kHz stereo PCM, bounded to ten minutes and 200 MB per upload. The browser gets a local upload ID. For My Voices, Heart resolves the selected recording against the saved profile, checks that the take is still available, and blocks known multi-speaker or pending-review takes.
3. The queue runs setup or inference in order. Setup pins the code and model versions, validates file sizes and checksums, and uses isolated environments. Setup downloads come from GitHub and the model publishers. Inference uses the files already on disk.
4. Song planning preserves the caption and supplies arrangement codes. Short renders use at least 20 seconds of model context, or 30 seconds when generating a vocal stem. Music exports trim to the requested length and fade the cut. For generated vocals, Akustia checks the signal, separates the full guide, finds a sustained isolated vocal, and applies the same sample window to all stems. Conversion uses the recorded take captured when the job joined the queue and carries over the guide’s pitch and tempo.
5. Measure integrated LUFS and dBTP on the unprocessed separated stem or uploaded guide. In order, optionally high-pass at 95 Hz, remove stereo reverb with anvuew Mel-Band less aggressive, reduce noise with MossFormer2_SE_48K, low-pass at 17 kHz, and restore with Apollo, MossFormer2_SR_48K, or StoRM. Each enabled stage emits a sample-aligned WAV for comparison with the original guide. Apply the enabled pre-swap steps in order. Auto-gain sets one offset from sustained loudness. The stereo-linked rider follows active phrase levels. Dynamics calibrates serial peak and phrase compressors, de-esses, and applies an oversampled lookahead limiter. Only this dynamics step aims for the original LUFS with a ceiling at the lower of its measured dBTP and −1 dBTP. Keep the original sample count. After conversion, apply gentle EQ, compression, and short room reverb, then match the original levels again. An already converted upload is aligned from the start and receives finishing only. The job stores levels for the input, each enabled gain step, the prepared guide, and the finished vocal. A failed or cancelled render leaves no finished artifacts.
6. In the split workflow, a mix is separated before the shared preparation steps. For YouTube, the host imports a bounded excerpt into the job workspace using the existing audio importer. The splitter analyzes the prepared vocals and exports aligned WAVs plus a private turn map. A separate replacement job reuses those tracks, applies each selected reference to its singer, masks the result to the original turns, and recombines it with unselected vocals and any backing.

## Engines and compute

| Stage | Selected adapter | Reason |
| --- | --- | --- |
| Music and designed singing | ACE-Step 1.5 via the local `acestep.cpp` command-line workers | Source-reviewable GGML implementation with CPU and GPU options. Per-job workers can be stopped and release their memory before conversion begins. Use short previews on modest hardware. |
| Singing timbre | Seed-VC v1 44.1 kHz singing model | Zero-shot reference conditioning with pitch features and a length-preserving conversion path. The separate singing checkpoint is used with full precision on CPU. |
| Polish accent | Seed-VC V2 22.05 kHz with autoregressive style conversion | Opt-in for short speech clips with a Polish reference. Uses separate checkpoints. Resamples and matches the clip duration within a bounded adjustment before mixing. |
| Stem separation | BS-RoFormer ViperX epoch 317 FP16 | Isolate singing with eight-second windows and four-second overlap. Keep the model's 44.1 kHz vocal and subtract the time-aligned vocal from the 48 kHz mix to obtain the backing. |
| Guide cleanup and restoration | Stereo anvuew Mel-Band less aggressive, MossFormer2 SE, then Apollo, MossFormer2 SR or StoRM | Each stage is optional. The 95 Hz high-pass comes first. The 17 kHz low-pass follows denoising and precedes restoration. Both start enabled. De-reverb can use Vulkan with CPU fallback. Both MossFormer2 stages run at 48 kHz and share a CPU runtime. |
| Audio IO and mix | Existing Mymio FFmpeg | Decode uploads into bounded PCM, normalize sample rates, preserve the original timeline by trimming or padding, mix, cap peak output, and produce downloadable audio. |

[ACE-Step service and hardware documentation](https://github.com/ACE-Music/acestep.cpp) · [Seed-VC runtime](https://github.com/Plachtaa/seed-vc) · [Seed-VC checkpoints](https://huggingface.co/Plachta/Seed-VC) · [BSRoformer.cpp v0.1.0](https://github.com/chenmozhijin/BSRoformer.cpp/releases/tag/v0.1.0)

Akustia uses private runtime environments for model code and reuses the existing FFmpeg binary. The managed Windows music runtime uses CPU. An external ACE-Step build can enable Vulkan or CUDA. BS-RoFormer runs in a native subprocess with Vulkan and CPU options. Seed-VC uses CPU or NVIDIA CUDA through PyTorch. The host reports missing runtime, model, or decoder requirements before generation. First-run downloads can be large, especially the PyTorch stack and model weights.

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
| `GET /api/akustia/jobs` and `POST /api/akustia/jobs` | Read history and queue a render. `vocal_restoration` defaults to `mossformer-sr`. It also accepts `apollo` and `storm` for My Voices conversion. `vocal_stages` controls the five preparation steps independently. `vocal_processing` contains independent `auto_gain`, `gain_rider`, and `dynamics` switches with gain targets. `language` selects the language of generated singing. An explicit `accent_conversion: true` with `language: pl` selects V2 for a replacement job. The host resolves the reference's recorded language from My Voices. |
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
