# Akustia architecture

Akustia is a local Mymio Live extension for making tracks, generating singing performances, and replacing a vocal in an existing mix. Its GitHub release contains the extension code. Model files and runtime dependencies are installed on request.

The host owns source access and My Voices lookups. Akustia resolves model and device compatibility before queuing, runs one heavy job at a time, and records the settings used by each renderer. Completed stage artifacts can be reused on retry when their inputs and recipe still match.

## Workflows

| Workflow | Inputs | Processing | Outputs |
| --- | --- | --- | --- |
| Create music | Style prompt, duration, optional lyrics, optional seed | Generate a track with ACE-Step. Instrumentals use the model's instrumental mode. Songs can include a singer described in the prompt. | Full mix |
| Create vocals | Lyrics and vocal direction, or a clean singing performance. Optionally choose a My Voices take for timbre. | Generate a guide song and isolate its singing, or use the supplied singing guide. For My Voices conversion, condition on the selected take while preserving the guide's pitch and timing. | Guide when generated, vocal stem, optional reference-conditioned vocal |
| Replace vocals | Original mix, then either a ready vocal stem or a My Voices target | Split the mix into backing and original singing. Clean the singing guide, convert the vocal and apply a light finish, or align an uploaded replacement. Remix with independent vocal and backing gain and peak protection. | Original vocal, backing, replacement vocal, new mix |

A speaking reference supplies identity. The model needs an actual singing guide for rhythm, pitches and lyrics. Generated or imported audio remains on the computer during processing. Replacing vocals keeps the separated backing as the mix source. A separator can leave some vocal bleed, especially in harmonies or heavily reverberant recordings.

### Reuse a finished render

The result player passes a job ID and artifact name to the next workflow. It can also pass a selected waveform range, language, and available lyrics. The receiving workflow validates the exact artifact and keeps a private source snapshot for recovery.

| Finished output | Where it can go |
| --- | --- |
| Full mix | Cover, Repaint, Mashup, Accompaniment, style reference, singer analysis, vocal replacement, mix polish, or Quick Video |
| Backing track | Cover, Repaint, Mashup, style reference, mix polish, or Quick Video |
| Vocal or prepared stem | Accompaniment, singer analysis, a new vocal guide, replacement vocal, a pitch reference, or Quick Video |
| Pitch preview | Assign it to the original singer or mix a whole vocal with its aligned original backing |
| Lyric timing | Open an exact editable draft, export LRC or JSON, or render a lyric video |

Split and replacement can reuse an aligned vocal and backing pair from the selected mix. Accompaniment can reuse that vocal as its guide. An exact match is required before skipping input separation. A repaint or style-reference handoff can start with the selected waveform range. Saved lyric revisions stay attached to their soundtrack and can pass to a duration-matched mix polish version.

## Remix workspace

Generate takes a brief or lyrics and starts from an empty audio canvas. Remix starts from audio you own in Akustia. It has separate tools for Cover, Repaint, Mashup, and Vocal to backing. All four join the same render queue and use the same result player, download, and version history. Prepared source files and pending renders stay local.

| Contract | Input and output | Implementation |
| --- | --- | --- |
| Asset intake | An ordered list of owned upload IDs or completed job and audio asset IDs. Resolve to readable audio and report frame count, channel count, sample rate, and duration. | The host validates identifiers and shape. The worker retains immutable source snapshots for retry. New processing uses stereo 48 kHz, 24-bit PCM, and existing 16-bit sources remain readable. |
| Conditioning | A prepared audio guide, optional independent style audio, a caption, optional lyrics and musical metadata, and compatible inference controls. Repaint also takes a mask in source coordinates. | `Engines.transform_music` sends the normalized request to the local music worker. It validates duration, rejects silent or invalid output, and observes progress, effective device, and cancellation. |
| Audio processing | Aligned source audio before inference and known-length stems after inference. | The transform processor owns trimming, resampling, level matching, source guide mixing, repaint stitching, optional vocal extraction, and final output gain. The worker publishes each finished result together. |
| Job orchestration | Submit an ordered source list and recipe, then receive a job ID. Query queue progress and retrieve completed assets by ID. | Jobs run asynchronously in the existing single worker queue. Setup, retry, and cancellation use the existing scheduler. The seed is recorded before scheduling. A verified generation checkpoint can be reused after a finishing failure. Partial files never appear as finished assets. |

### Mashup

Choose two to six tracks and set each track's influence. Zero excludes a track from the guide, and at least two tracks need positive influence. Preparation converts all tracks to the same stereo format. Automatic alignment estimates tempo and key, then aligns detected beats when confidence allows. Manual offsets take priority. A supplied source BPM overrides the estimate and can be matched to the target BPM with pitch-preserving stretching. Optional offsets line up downbeats or phrases, and source keys allow pitch alignment with a target key. Gain matching reduces accidental dominance before combining the weighted signals. The **Blended reference** result lets you hear what the model was given.

The music worker conditions on one audio guide. Mashup combines the aligned sources before inference and uses the text and lyrics to guide the regenerated track. It can borrow audible patterns from several sources. Track weights control the guide, while the model determines how much of each idea survives in the new arrangement.

### Local engine

Setup pins the v0.1.8 source archive to commit `dce621408bee8c31b4fcf4811682eb9359e1bc94`. Each model comes from a fixed repository revision with SHA-256 pins in `backend/ace018_assets.py`. The worker imports the local source, loads checkpoints offline and runs a single seeded output per invocation. The selected device, model fingerprint, solver and effective step count are part of the recovery key. Hardware and library differences can still affect results.

All synthesis uses the pinned Python worker. Prompt improvement calls the official [format_sample API](https://github.com/ACE-Music/ACE-Step-1.5/blob/v0.1.8/acestep/inference.py) with the local 5 Hz model on CPU. The same language model supplies missing words through the upstream song planning API. The render saves the words and musical settings before synthesis. Resume checks the prompt, writer, seed, language and arrangement before reusing this plan. Supplying lyrics or choosing instrumental skips automatic writing. Planner audio codes can switch the upstream task to Cover, so the host forwards only the words and missing musical metadata. `AKUSTIA_ACE_BIN` and `AKUSTIA_ACE_MODELS` configure the fallback writer for older offline installations.

For a fresh project Akustia prefers an installed XL Base, Standard Base, XL SFT, then Turbo. Manual choices take priority. The selected profile is saved when the job enters the queue. The optional Base quality preset uses 64 steps, guidance 8, adaptive guidance and shift 3. More steps take longer and do not guarantee a closer match. For machines with limited memory, Standard Base supports the same four editing workflows as XL Base.

### Prompt improvement

The helper and the typed description editor both send a brief to `POST /api/akustia/song-prompt/refine`. The isolated worker receives caption, lyrics, seed and metadata locks in a temporary file. Only the new description and unlocked metadata suggestions return to the editor. Requests for instrumental backing stay instrumental. An unwritten song gets a temporary section outline as formatting context. The outline never replaces the lyric sheet.

The host serializes formatting requests, keeps the last 24 successful results in memory and cancels disconnected requests. Applying a result disables a second automatic rewrite. The conditioning preview resolves source and user settings before requesting formatting. An approved preview reuses its existing receipt.

### Cover

Provide one structure source and describe the target arrangement. **Restyle** uses the runner's compressed guide representation for a freer interpretation. **Preserve structure** uses full source latents to keep more melody and timing. An optional style recording supplies timbre independently of the structure source. Akustia takes up to 36 seconds from the chosen style crop. Add new lyrics or select instrumental output. Explicit BPM, key and length can override source estimates. Large tempo and length changes can weaken melodic similarity. Mashup offers the same arrangement controls for its blended guide. [Native cover modes](https://github.com/ACE-Music/ACE-Step-1.5/blob/v0.1.8/acestep/inference.py)

**Flow Edit** compares the original description and lyrics with the target. Set the start and end as fractions of the denoising schedule and choose one to three passes. The interval must contain at least one step. This mode uses Euler with ODE, full source conditioning and no additional source blend, adaptive guidance, wavelet correction or variation. For an ordinary cover, structure influence controls the fraction of conditioned steps and source blend controls how closely the initial state follows the recording.

### Repaint

Specify a start and end inside the source. The processor builds a bounded window with context on both sides and translates the edit interval into the window's clock. The runner regenerates the masked section. ACE-Step applies the selected strength to the explicit mask. Akustia crossfades only at its edges and leaves the replacement free of the previous take in the middle. It writes back the edited region at the same sample offsets. In the canonical WAV, frames outside the edit are unchanged and total length is preserved. Review **Before the edit** and **Full mix** using the shared playhead.

### Vocal to backing

Mixed inputs use vocal extraction by default. Skip extraction for an already isolated vocal. The vocal retains its leading silence, gaps, and ending. The requested genre and instrumentation lead the model caption, with optional lyric or timing cues and tempo and key metadata. The generated audio is separated to remove remaining vocals. Export a backing stem alone or keep the original/extracted vocal, backing, and their gain-staged mix as separate outputs.

**Follow vocal guide** uses instrumental conditioning and sets vocal influence to 25% by default. Lower influence gives the new arrangement more room. At zero the source still supplies the duration. **Complete arrangement** uses full vocal conditioning with Standard Base or XL Base, generates a complete performance, and isolates the backing. An optional style recording supplies a separate timbre reference in either mode.

The result recipe records whether the backing matches the vocal's sample clock, available backing tempo and key estimates, and the level of the vocal stem removed from the generated mix. Estimates can be inconclusive and playback with the original vocal is the way to assess phrasing, harmony and residual vocal bleed. [Native completion and timbre conditioning](https://github.com/ACE-Music/ACE-Step-1.5/blob/v0.1.8/acestep/inference.py)

### Final mix polish

AI mix polish runs locally on a finished mix or Vocal to backing instrumental. The choice defaults to Off. Balanced, Clarity and Warmth use bounded mastering instructions and leave the original export available for comparison. The exporter matches loudness and duration to the input and applies a peak ceiling. Vocal reverb is applied separately during vocal finishing.

The worker uses overlapping 30-second windows and reads local inference files. Setup verifies the pinned checkpoint and codec with short offline inference. An original mix preview remains available while polish runs. A failed polish preserves the original and can be retried separately. The output guard checks for sustained dropouts before loudness matching and peak limiting. [SonicMaster project](https://amaai-lab.github.io/SonicMaster/)

### Validation and reproducibility

`POST /api/akustia/jobs/remix` accepts `kind`, `sources`, `settings`, and optional `version_name`. Each source uses `upload_id` or `job_id` plus the audio asset `name`. The service checks source roles, distinct assets, finite settings, seed, key and meter syntax, active mashup references, decoded audio lengths, and model and device compatibility. The supported music render length is up to 180 seconds on CPU or 240 seconds on CUDA. These limits apply to the generated region and context for Repaint. Source uploads can be longer. Retries retain the seed and original inputs. Results may vary across runtime builds, model weights and device backends.

The runner reports preparation, inference, and output processing through the stage log. Missing setup blocks submission with an actionable message. Cancellation stops the current worker. A retry retains source IDs and snapshots and creates a separate version. Sound checkpoints use fingerprints of their source audio, model and effective request. The result's sample count and checksum must match before reuse. Only validated audio receives playback and download URLs.

For conditioning details, see the [pinned generation parameters](https://github.com/ACE-Music/ACE-Step-1.5/blob/v0.1.8/acestep/inference.py).

## Data flow and quality controls

### Conditioning and lyric timing hooks

| Hook | Contract | What Akustia passes on |
| --- | --- | --- |
| Reference intake | Resolve each owned upload or artifact ID, validate its role and interval, and return an immutable readable handle with a clock and influence. An analyzer may report musical properties before inference. | Create Music and Mashup blend style references. Cover needs a structure source and Accompaniment needs a vocal stem. Each accepts a second style reference for timbre. Repaint takes an inpaint base. Inputs are prepared as stereo 48 kHz audio. Weight zero excludes a blended reference. Different crops of the same track can be used in one blend. |
| Metadata resolution | Accept separate musical and inference controls. Return a resolved value and its source for each field. | For musical fields the priority is a manually entered value, then a reliable estimate from the first active reference, then a rewrite suggestion, then the workflow default. Empty fields are automatic. The audio clock remains fixed for Repaint and Accompaniment. The original prompt, resolved caption and lyrics, descriptors, section outline, seed, diffusion steps, guidance, and reference strengths are recorded on the job. |
| Query rewriting | Accept the original brief, draft lyrics, workflow, locked fields, and rewrite mode. Return a caption, descriptive tags, formatted lyrics, and suggestions. | Off keeps the original text. Normalize cleans layout and section tags locally. The isolated music LM formats a caption with `ace_format`, or writes a caption, genres and a lyric sheet with `ace_expand`. Saved `creative_expand` requests select expansion where supported. Instrumentals and accompaniment always keep their lyrics or timing guide. A failed preview retains the original text and marks the fallback. |
| Inference | Accept resolved text, metadata, seed, compatible inference settings, and prepared audio. Return a playable audio result and execution metadata. | Create Music sends its blended style guide through the native reference-audio input. Remix sends its structure, vocal, or masked source through native source audio. The optional separate style input uses native timbre conditioning. The result recipe records effective inference settings and device when reported. |
| Lyric timing | Take a finished vocal or full mix, lyric text, language hint, and line or word granularity. Return timed cues and confidence. | The local recognizer supplies word positions. Alignment uses the supplied sheet when present, preserves repeated sections, and marks approximate timings for review. An opted-in render publishes audio, `lyrics.lrc`, `lyric-timestamps.json` and the editable timing chart. A timing failure leaves the finished audio available with a separate status. |

**Prompt preparation**

The helper and automatic previews share one local LM worker. The caption path uses the pinned formatter with an early stop. Full rewriting uses the [v0.1.8 inspiration prompt and constrained decoder](https://github.com/ACE-Music/ACE-Step-1.5/blob/v0.1.8/acestep/llm_inference.py) to include the user's musical controls alongside the language. The worker releases its memory before audio generation. An approved preview can be reused for the same input for 15 minutes. Editing the input invalidates that approval.

The [musicians’ guide](https://github.com/ACE-Music/ACE-Step-1.5/blob/main/docs/en/ace_step_musicians_guide.md#writing-prompts-talking-to-the-ai) informs the distinction between sound and arrangement. Describe instruments, genre, mood, vocal texture and production in the caption. Put changes over time in the lyric sheet, for example `[Verse 1 - whispered]` or `[Chorus - anthemic]`. Capitalization and parenthesized responses survive section normalization. The line and duration checks are writing hints based on vowel groups. They never cut the lyrics. Section order and the words of a draft guide the model. Review the result before applying it.

The conditioning API uses owned audio IDs. File uploads and YouTube imports both return an upload ID that can be used for Create Music, Remix, lyric timing, or Quick Video. `POST /api/akustia/uploads/youtube` accepts a YouTube video URL and optional start and end times. Akustia stages an excerpt of up to six minutes, keeps its original video coordinates in the render recipe, and reuses an identical imported excerpt. Preview and later edits use the excerpt's local clock.

Generate can use one to six style references and Mashup requires at least two active references. The local runner uses one prepared style guide for a set of references. Per-source influence controls the guide mix, while role-specific strength determines the reference relationship at inference. The seed and rewrite receipt survive retry. Recognition is cached by audio identity, language, recognizer version and source interval. Numerical reproducibility depends on keeping the same runtime, model weights and device.

`POST /api/akustia/conditioning/preview` returns the original and prepared brief, metadata sources, rewrite status, and seed. Use the receipt's seed with the same conditioning object to reproduce that preview's variation. `musical` includes `bpm`, `key_scale`, `time_signature`, `duration_seconds`, `language` and `sections`. `inference` includes `music_profile`, `solver`, `seed`, `steps`, `guidance_scale` and `strengths`. Advanced controls include `infer_method` (ODE or SDE), `shift`, `use_adg`, `dcw_enabled`, `cfg_interval_start`, `cfg_interval_end` and `retake_variance`. SDE requires Euler. Nonzero variation derives a second seed from the saved seed. Cover and Mashup accept `cover_noise_strength` or `flow_edit_morph` with `flow_edit_source_caption` or `flow_edit_source_lyrics` and optional `flow_edit_n_min`, `flow_edit_n_max` and `flow_edit_n_avg` in `settings`. Remix uses `sources` for reference items. Job submissions accept optional `lrc_granularity` of `line_level` or `word_level`.

Quick Video accepts standard line LRC and enhanced word LRC. Imported timestamps enter the same editor used by automatic timing and manual cues. The JSON export records `start_ms`, `end_ms`, `text`, `section` and `confidence`, plus word cues when requested. To update one passage, submit `previous_job` and a validated `region` to `POST /api/akustia/lyric-timing`. A Repaint with a compatible original timing can reuse cues outside the edited passage. Review flagged lyrics before exporting. [LRC format reference](https://amll.dev/en/guides/lyric/formats)

Quick Video can crop the composed frame after artwork, labels, and lyrics are drawn. The saved crop records fractional coordinates in the original canvas. Cropping a finished video creates a linked version from the selected MP4 and keeps its original audio stream and timing.

Validation failures use a human-readable message and an `X-Akustia-Error` code for clients where the module supplies one. Examples include `reference_role_invalid`, `reference_crop_invalid`, `metadata_conflict` and `invalid_previous_timing`. Completed renders record `rewrite_state` and any lyric review or failure status separately from the audio. [Native ACE-Step conditioning reference](https://github.com/ACE-Music/ACE-Step-1.5/blob/v0.1.8/acestep/inference.py)

1. Pick a task in Live. Akustia lists the exact engines it needs before submitting. A supplied clean vocal guide skips both music generation and separation. A supplied replacement stem skips voice conversion.
2. FFmpeg decodes uploads into stereo 48 kHz, 24-bit PCM. Canonical 16-bit and 24-bit WAV uploads retain their source samples. Uploads have a ten-minute and 200 MB limit. For My Voices, Heart resolves the selected recording and blocks known multi-speaker or pending-review takes.
3. The queue runs setup or inference in order. Setup pins code and model versions, validates file sizes and checksums, and uses isolated environments. Setup downloads come from GitHub and the model publishers. Inference uses the files already on disk. The music setup test checks that the selected runtime and assets generate a playable short sample on the selected device.
4. Song planning preserves the caption and requested duration. The renderer receives text and musical parameters. The optional lyric writer never supplies audio codes. For generated vocals, Akustia checks the signal, separates the full guide, finds a sustained isolated vocal, and applies the same sample window to all stems. Conversion uses the recorded take captured when the job joined the queue and carries over the guide’s pitch and tempo.
5. Measure integrated LUFS and dBTP on the unprocessed separated stem or uploaded guide. In order, optionally high-pass at 95 Hz, remove stereo reverb with anvuew Mel-Band less aggressive, reduce noise with MossFormer2_SE_48K, low-pass at 17 kHz, and restore with Apollo, MossFormer2_SR_48K, or StoRM. Each enabled stage emits a sample-aligned WAV for comparison with the original guide. Apply the enabled pre-swap steps in order. Auto-gain sets one offset from sustained loudness. The stereo-linked rider follows active phrase levels. Dynamics calibrates serial peak and phrase compressors, de-esses, and applies an oversampled lookahead limiter. Only this dynamics step aims for the original LUFS with a ceiling at the lower of its measured dBTP and −1 dBTP. Keep the original sample count. After conversion, apply gentle EQ, compression, and short room reverb, then match the original levels again. An already converted upload is aligned from the start and receives finishing only. The job stores levels for the input, each enabled gain step, the prepared guide, and the finished vocal. A failed or cancelled render leaves no finished artifacts.
6. In the split workflow, a mix is separated before the shared preparation steps. For YouTube, the host imports a bounded excerpt using the existing audio importer. The splitter exports aligned WAVs plus a private turn map. Shared vocals stay together and the analysis reports overlap, unassigned time, and brief speaker evidence for review. A replacement job uses the selected references and converts source-active regions in bounded overlapping checkpoints. It masks the result to the original turns and recombines it with unselected vocals and the backing.

## Engines and compute

| Stage | Selected adapter | Reason |
| --- | --- | --- |
| Music and designed singing | Local [ACE-Step 1.5 v0.1.8](https://github.com/ACE-Music/ACE-Step-1.5/releases/tag/v0.1.8) Python worker | Turbo supports 1 to 8 steps with fixed guidance. For partial covers the worker records how many denoising steps remain after blending and how many use the source, based on the device’s timestep schedule. Standard Base and XL Base default to 32 steps and support native completion. XL SFT defaults to 50 steps. Base and SFT use guidance 5.0. Euler and Heun are available, and old DPM++ drafts reopen with Euler. |
| Singing timbre | Seed-VC v1 44.1 kHz singing model | Zero-shot reference conditioning with pitch features and a length-preserving conversion path. One job-local worker reuses its loaded models across saved chunks. |
| Polish accent | Seed-VC V2 22.05 kHz with autoregressive style conversion | Opt-in for short speech clips with a Polish reference. Uses separate checkpoints. Resamples and matches the clip duration within a bounded adjustment before mixing. |
| Stem separation | BS-RoFormer ViperX epoch 317 FP16 | Isolate singing with overlapping windows and subtract the time-aligned vocal from the 48 kHz mix. Automatic device selection may retry supported Vulkan failures on CPU. Explicit device selection reports its own failure. |
| Guide cleanup and restoration | Stereo anvuew Mel-Band less aggressive, MossFormer2 SE, then Apollo, MossFormer2 SR or StoRM | Each stage is optional. The 95 Hz high-pass comes first. The 17 kHz low-pass follows denoising and precedes restoration. Both start enabled. De-reverb can use Vulkan with CPU fallback. Both MossFormer2 stages use a 48 kHz CPU runtime. Restoration preserves useful source bands and applies the selected model where it can add or correct detail. |
| Pitch preparation | RMVPE pitch tracking with PC-NSF-HiFiGAN synthesis | A shared pitch contour keeps the stereo channels in step. Centered sources use one pass. The result retains source and target pitch summaries for review. |
| Audio IO and mix | Existing Mymio FFmpeg | Decode uploads into bounded PCM, normalize sample rates, preserve the original timeline by trimming or padding, mix, cap peak output, and produce downloadable audio. |

[ACE-Step service and hardware documentation](https://github.com/ACE-Music/ACE-Step-1.5/tree/v0.1.8) · [Seed-VC runtime](https://github.com/Plachtaa/seed-vc) · [Seed-VC checkpoints](https://huggingface.co/Plachta/Seed-VC) · [BSRoformer.cpp v0.1.0](https://github.com/chenmozhijin/BSRoformer.cpp/releases/tag/v0.1.0)

Akustia uses private runtime environments for model code and reuses the existing FFmpeg binary. The managed music runtime uses PyTorch on CPU or NVIDIA CUDA. BS-RoFormer runs in a native subprocess with Vulkan and CPU options. Seed-VC uses CPU or NVIDIA CUDA through PyTorch. The host reports missing runtime, model, or decoder requirements before generation. First-run downloads can be large, especially the optional XL profiles and the PyTorch stack.

## Extension boundary

- Mymio Heart owns the extension registry, local HTTP authorization, and looking up a My Voices profile and take. A job receives a copy of the exact authorized reference. It never sends the voice profile or reference to a model download endpoint.
- Akustia owns its control room, model adapters, job scheduler, processing pipeline and artifacts under its own local data directory. Install versioned sources through the existing GitHub checksum-verifying Extensions manager.
- Run one heavy job at a time in Akustia. Launch inference subprocesses with explicit input and output files. Do not hold the Live speech scheduler lock during music generation. Persist lifecycle state, restrict upload size and duration, and keep completed outputs independent of scratch files.
- A process restart marks interrupted work explicitly. Preview and download use opaque job and asset IDs. Executable paths, model endpoints and local filesystem paths are unavailable in normal browser job payloads. Raw input tracks and voice references stay private to the local instance.

## Host interface

| Endpoint | Responsibility |
| --- | --- |
| `GET /api/akustia/catalog` | Report model readiness, verification and available devices and controls, upload limits, supported singing language codes, and My Voices takes. |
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
