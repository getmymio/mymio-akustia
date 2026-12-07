# Akustia

Akustia is a local music and vocal workspace for Mymio. Make a track from a prompt, create a singing stem, or replace the vocals in an existing recording. You can use a recording from **My Voices** to give a sung performance that voice’s timbre.

## Install

1. In Mymio Live, open **Settings → Extensions**, find **Akustia**, and select **Install**. If Akustia is missing, download **mymio-akustia-host.zip** from the [latest Akustia release](https://github.com/getmymio/mymio-akustia/releases/latest). Extract it to a new folder and follow its README to start Mymio. To move saved voices into a fresh installation, export them from **My Voices** and import the ZIP there.
2. Select **Open**, then choose **Model setup** in Akustia. Pick your task and check its required models. Install any missing models there. Use **All models** to see device options for each engine.
3. Open **Workflow guide** for the current task to see what to provide and where to find the result. Start with a short preview. The first run takes longer while the models load, especially on CPU.

Use the current compatibility bundle if you installed Mymio through an earlier Akustia release. It includes the shared audio tools and recognizes level-prepared recordings from My Voices. Leave the optional OmniVoice download unchecked if you are setting up Mymio for Akustia alone.

## Languages

Use **Interface language** to choose English, Polski, Deutsch, Français, Italiano, Svenska or Español. **Automatic** follows your browser’s first supported language. Akustia remembers your choice in that browser.

Use **Singing language** to select the language for a new song or generated vocal. **Automatic** lets the model infer the language from your instructions or lyrics. The same model files cover all seven languages. Standard vocal replacement uses the words and timing of the uploaded material. If Akustia asks you to update Mymio to select a singing language, use the current compatibility bundle from the release.

## Create

| Task | What to provide | What you can download |
| --- | --- | --- |
| **Create music** | Describe the music. Add lyrics for a song, or choose **Instrumental**. | The full mix as WAV. |
| **Create vocals** | Generate a vocal from lyrics and a description. With **My Voices**, you can use a generated guide or upload a clean sung guide and apply a saved voice to it. | The vocal WAV. A generated guide also produces a mix and backing. |
| **Replace vocals** | Upload a song, then choose a My Voices recording or add a replacement vocal stem. Line up an uploaded stem with the start of the original track before importing it. | The original vocal, backing, replacement vocal and new mix. |

A saved speaking sample supplies the voice’s timbre. The singing guide supplies the words, melody and timing. Use a clean recording of one speaker and listen to the result before using it. When generating a new vocal, describe the singer and keep the accompaniment sparse. Akustia looks for an audible lead-vocal passage and keeps all the stems aligned. Stem separation can leave traces of the original singer in the backing.

When replacing a vocal with a saved voice, Akustia filters low rumble and reduces reverb and repeated echoes on the isolated guide before conversion. It applies gentle EQ, compression, a touch of room reverb and peak control to the converted vocal before mixing. Strong effects already in a recording can remain audible.

### Polish accent preview

In **Replace vocals**, upload a spoken clip of up to 30 seconds and choose a Polish recording from **My Voices**. Set **Guide language** to **Polish**, then turn on **Polish accent preview**. This uses a separate experimental model for speech or spoken rap. A clear Polish recording with one speaker gives the model a pronunciation reference. It uses up to the first 25 seconds of the recording. Compare the original and preview for changed or omitted words and differences in rhythm. Use standard vocal replacement for material that needs to preserve the melody.

## Models and hardware

- **ACE-Step** creates music and singing. The Windows x64 setup installs a CPU runner and about 3.3 GB of weights. A [source-built ACE-Step runner](https://github.com/ACE-Music/acestep.cpp) can enable Vulkan or CUDA. Set `AKUSTIA_ACE_BIN` to its executable folder. On macOS or Linux, supply your own ACE-Step build.
- **BS-RoFormer** separates vocals from a mix using the ViperX epoch 317 FP16 model. Setup downloads the 640 MB source checkpoint and converts it locally into a 320 MB GGUF. **Automatic** tries Vulkan when the runner is available and can retry the same model on CPU. The installed runner handles separation without loading PyTorch. [BSRoformer.cpp](https://github.com/chenmozhijin/BSRoformer.cpp) · [ViperX checkpoint](https://github.com/TRvlvr/model_repo/releases/tag/all_public_uvr_models)
- **FRCRN** cleans the guide after a 78 Hz high-pass and detected repeat-echo reduction. [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio)
- **Apollo (Fast)** restores the cleaned vocal and is the default on Windows x64. **StoRM (Slow)** is an optional 16 kHz speech restoration model that can take much longer on CPU. Set up the restoration model you select for your job. [Apollo](https://github.com/JusperLee/Apollo) · [StoRM](https://github.com/sp-uhh/storm)
- **Seed-VC** converts singing to the selected voice. Setup downloads the pinned source and about 2.5 GB of models, plus the isolated Python environment. Even a short clip can take a few minutes to convert on CPU. [Seed-VC source and license](https://github.com/Plachtaa/seed-vc)
- **Seed-VC V2** is an optional accent conversion model with about 2.6 GB of weights. It runs locally on CPU or NVIDIA CUDA through PyTorch. The Polish recording supplies the target accent. The model can change cadence and pronunciation, so start with a short clip and audition it. [Seed-VC V2 model and options](https://github.com/Plachtaa/seed-vc#usage)

Before a My Voices swap, choose which steps to use in **Pre-swap processing**. Auto-gain applies one fixed offset from the strongest sustained passages. Vocal rider gently follows the level of each phrase and leaves room for its transients. Both are off initially. Pre-swap dynamics is on initially and applies serial compression, light de-essing, and a lookahead limiter. Its final loudness and peak targets come from the original vocal. Open **Vocal levels** on a job to compare the measurements and see the calculated thresholds.

On Intel Macs, copy `akustia/models/bs-roformer/viperx-317-fp16.gguf` from a completed setup on another computer before installing the runner. The pinned conversion tools use a PyTorch build available for Apple Silicon, Windows and Linux. [PyTorch wheel availability](https://pypi.org/project/torch/2.8.0/)

Generated tracks can be 10 to 180 seconds. Uploaded audio can be up to 10 minutes and 200 MB per file. Models, uploads and results are stored in the `akustia` folder inside your Mymio data directory. Use audio and voice recordings you have permission to use.

See the [architecture](ARCHITECTURE.md) for the editing pipeline, process boundaries and verification plan. Akustia is licensed under [AGPL-3.0-only](LICENSE). The engines and weights retain their own licenses.
