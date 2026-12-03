# Akustia

Akustia is a local music and vocal workspace for Mymio. Make a track from a prompt, create a singing stem, or replace the vocals in an existing recording. You can use a recording from **My Voices** to give a sung performance that voice’s timbre.

## Install

1. In Mymio Live, open **Settings → Extensions**, find **Akustia**, and select **Install**. If Akustia is missing, download **mymio-akustia-host.zip** from the [latest Akustia release](https://github.com/getmymio/mymio-akustia/releases/latest). Extract it to a new folder and follow its README to start Mymio. To move saved voices into a fresh installation, export them from **My Voices** and import the ZIP there.
2. Select **Open**, then choose **Model setup** in Akustia. Install the models listed for your task. Models download once and generation runs on your computer.
3. Start with a short preview. The first run takes longer while the models load, especially on CPU.

Use the current compatibility bundle if you installed Mymio through an earlier Akustia release. It includes the shared audio tools and recognizes level-prepared recordings from My Voices. Leave the optional OmniVoice download unchecked if you are setting up Mymio for Akustia alone.

## Languages

Use **Interface language** to choose English, Polski, Deutsch, Français, Italiano, Svenska or Español. **Automatic** follows your browser’s first supported language. Akustia remembers your choice in that browser.

Use **Singing language** to select the language for a new song or generated vocal. **Automatic** lets the model infer the language from your instructions or lyrics. The same model files cover all seven languages. An uploaded guide or original vocal keeps its words and timing. If Akustia asks you to update Mymio to select a singing language, use the current compatibility bundle from the release.

## Create

| Task | What to provide | What you can download |
| --- | --- | --- |
| **Create music** | Describe the music. Add lyrics for a song, or choose **Instrumental**. | The full mix as WAV. |
| **Create vocals** | Generate a vocal from lyrics and a description. With **My Voices**, you can use a generated guide or upload a clean sung guide and apply a saved voice to it. | The vocal WAV. A generated guide also produces a mix and backing. |
| **Replace vocals** | Upload a song, then choose a My Voices recording or add a replacement vocal stem. Line up an uploaded stem with the start of the original track before importing it. | The original vocal, backing, replacement vocal and new mix. |

A saved speaking sample supplies the voice’s timbre. The singing guide supplies the words, melody and timing. Use a clean recording of one speaker and listen to the result before using it. When generating a new vocal, describe the singer and keep the accompaniment sparse. Akustia looks for an audible lead-vocal passage and keeps all the stems aligned. Stem separation can leave traces of the original singer in the backing.

## Models and hardware

- **ACE-Step** creates music and singing. The Windows x64 setup installs a CPU runner and about 3.3 GB of weights. A [source-built ACE-Step runner](https://github.com/ACE-Music/acestep.cpp) can enable Vulkan or CUDA. Set `AKUSTIA_ACE_BIN` to its executable folder. On macOS or Linux, supply your own ACE-Step build.
- **Demucs** separates vocals from a mix. Its model is about 84 MB plus a dedicated PyTorch environment. [Demucs source](https://github.com/facebookresearch/demucs)
- **Seed-VC** converts singing to the selected voice. Setup downloads the pinned source and about 2.5 GB of models, plus the isolated Python environment. Even a short clip can take a few minutes to convert on CPU. [Seed-VC source and license](https://github.com/Plachtaa/seed-vc)

Generated tracks can be 10 to 180 seconds. Uploaded audio can be up to 10 minutes and 200 MB per file. Models, uploads and results are stored in the `akustia` folder inside your Mymio data directory. Use audio and voice recordings you have permission to use.

See the [architecture](ARCHITECTURE.md) for the editing pipeline, process boundaries and verification plan. Akustia is licensed under [AGPL-3.0-only](LICENSE). The engines and weights retain their own licenses.
