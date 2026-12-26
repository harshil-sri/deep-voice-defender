# Deep Voice Defender

Checks whether a voice recording is a real person or AI-generated, including compressed, noisy voice notes like the ones people forward on messaging apps.

Give it an audio file and it answers **real**, **fake** or **uncertain**, with an estimated probability for the whole recording and for each part of it.

![Error rates of the old and new models on seven test sets](results/v3/before_after.png)

## Results

None of these test sets was used in training. The score is the equal error rate (EER): lower is better, and 50% is the same as guessing.

| Test set | What it is | Old CNN | New detector |
|---|---|---:|---:|
| In-the-Wild | Public figures, real recordings and deepfakes from the internet | 50.0% | **3.4%** |
| In-the-Wild, Opus 16 kbps | The same clips through voice-note style compression | 46.7% | **3.9%** |
| In-the-Wild, phone | The same clips at phone-line quality | 49.9% | **3.8%** |
| SONAR | Newer AI voices, including OpenAI's | 48.2% | **1.7%** |
| ASVspoof 2019 LA eval | Older academic benchmark, silence trimmed | 34.8% | **2.5%** |
| ASVspoof 2021 LA | The same kind of fakes over phone and internet codecs | 39.4% | **4.7%** |
| DFADD | Diffusion and flow-matching voices | 22.3% | **12.3%** |
| CD-ADD | Voice cloning systems | 47.5% | **0.1%** |

In-the-Wild is the number to trust most: 3.4% on a random sample of 5,997 clips from 54 speakers. The 95% interval is 2.9 to 3.9 when resampling clips, and 2.4 to 4.7 when resampling whole speakers, which is the more honest one. For every other set, the real speech comes from the same source collections as some of the training data, so speakers, and possibly recordings, may overlap. The old CNN column is the variant that scored best on the ASVspoof 2019 benchmark, averaged over three training runs. Another variant did slightly better on some rows, but none got below 42% on In-the-Wild or SONAR.

This is how the three answers split on the clean In-the-Wild clips, using one 4-second segment per clip. The tool itself takes the median over the whole recording, so its rates may differ.

| | "real" | "uncertain" | "fake" |
|---|---:|---:|---:|
| Real recordings | 85.9% | 13.3% | 0.8% |
| Fakes | 0.8% | 5.6% | 93.6% |

Every model, test set and condition is in [`results/v3/table.md`](results/v3/table.md), and [`results/v3/summary.json`](results/v3/summary.json) has the same numbers for use on a website.

## Where it fails

- **ElevenLabs is the weakest common case.** On 173 clips it said fake for 41%, uncertain for 35% and real for 24%.
- **StyleTTS2** is called fake only 19% of the time and one 2019 attack (A10) only 11%; most of the rest come back uncertain. FlashSpeech and NaturalSpeech3 are called fake about half the time.
- **It can doubt real people.** On DFADD's 609 real clips it said real for only 61%, uncertain for 32.5% and fake for 6.2%. That is its worst false-alarm rate on any test set.
- **Heavy noise makes it cautious.** With strong background noise (15 dB) it says real for only 49% of real In-the-Wild clips and uncertain for 50%. With compression on top, that is 41% and 57%.
- **New voice generators will appear** that it has never heard. A "real" verdict is not proof.
- **It has not been tested on actual WhatsApp messages.** The compression, noise and phone tests are simulated with the same kind of codec.
- It was trained mostly on English, with some German, French, Italian, Spanish and Chinese. Other languages, including Hindi, are untested.
- It judges speech only. It does not find short edits inside a genuine recording.

## From the first version to this one

The project started as a small CNN on spectrograms, trained on ASVspoof 2019. We kept working on it, and this version replaces the model, the training data and the audio preparation. The CNN stays in the repository as the baseline, retrained with the same design. The original single model scored 61.5% on In-the-Wild.

Edge silence is a known shortcut in ASVspoof 2019, so the new detector trims it. We then checked our own CNNs. In ASVspoof 2019, real clips have about 1.0 s of silence at the edges and fakes about 0.2 s, and the length of that silence alone, with no model, gets 17.6% EER. The CNNs scored 7-13% with the silence and 34-49% without it, which suggests they relied on it heavily. See [`scripts/silence_test.py`](scripts/silence_test.py).

## How it works

1. **Backbone:** the first 12 layers of [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m), a speech model from Meta, with a small classifier on top.
2. **No silence shortcut:** edges are trimmed and short clips are repeated instead of padded.
3. **Rough audio in training:** Opus, MP3, phone codecs, noise and echo are applied equally to real and fake clips.
4. **Real and fake speech from each of the first four sources,** so the model cannot learn "this dataset means fake". The last addition does not have this property: its real speech is all M-AILABS and its fakes are all MLAAD-tiny.
5. **Long recordings** are split into 4-second windows and judged by the median window.

What each step added, as In-the-Wild / SONAR error:

| Model | In-the-Wild | SONAR |
|---|---:|---:|
| Old CNN (same variant as above) | 50.0% | 48.2% |
| XLS-R on ASVspoof 2019 only (`only19`) | 11.6% | 38.4% |
| + ASVspoof 5 (`main`) | 11.2% | 43.3% |
| The same without rough audio (`noaug`) | 14.2% | 37.3% |
| `main` + Common Voice based fakes and ODSS (`plus`) | 6.9% | 16.6% |
| `plus` + 4,000 more steps, no new data (`control`) | 5.7% | 11.3% |
| **`plus` + MLAAD-tiny (`modern`, released)** | **3.4%** | **1.7%** |

Training on rough audio clearly helped on noisy In-the-Wild clips. On clean In-the-Wild clips the gain could be chance when whole speakers are resampled ([`speaker_bootstrap.json`](results/v3/speaker_bootstrap.json)). It did not help everywhere: `noaug` was better than `main` on clean SONAR, DFADD, CD-ADD and ASVspoof 2019.

## How the tests were kept fair

- The model and threshold were chosen on separate data: ASVspoof 5 dev, plus six voice systems (ElevenLabs, Polly, Hume, Kokoro, Luvvoice, Speechify) against YouTube speech. That second set also sets the "uncertain" range, so the ElevenLabs figures above are not from an untouched test.
- The rule for choosing between models was written in [`WORKLOG.md`](WORKLOG.md) before the scores were seen. The released model met it narrowly: its error on ASVspoof 5 dev rose by 0.49 points, and the limit was 0.5.
- The MLAAD step was added **because** an earlier model failed on SONAR. SONAR is therefore not a fully independent test of the released model. No OpenAI clips were used in training, and generators that also appear in SONAR, DFADD or CD-ADD were left out of the MLAAD data. Some overlap remains elsewhere: attacks A16 and A19 in the ASVspoof 2019 and 2021 tests use the same algorithms as two training attacks, and Grad-TTS is in both ASVspoof 5 training and DFADD.
- Each new model was trained once, so small differences between them may be chance.

## Use it

```bash
git clone https://github.com/harshil-sri/deep-voice-defender.git
cd deep-voice-defender
pip install -r requirements.txt
```

Then download the trained model (about 330 MB, non-commercial use only) from the [v3.0 release](https://github.com/harshil-sri/deep-voice-defender/releases/tag/v3.0) into `models/detector/`:

```bash
curl -L --create-dirs -o models/detector/best.pt https://github.com/harshil-sri/deep-voice-defender/releases/download/v3.0/best.pt
curl -L -o models/detector/calibration.json https://github.com/harshil-sri/deep-voice-defender/releases/download/v3.0/calibration.json
```

```bash
python -m detector.predict voice_note.opus     # one file, JSON output
streamlit run app.py                           # demo page: upload or record
uvicorn detector.api:app --port 8000           # API for a website
curl -F file=@voice_note.opus http://localhost:8000/analyze
```

```json
{"verdict": "fake", "probability_fake": 0.9968, "seconds": 8.83, "analysed_seconds": 8.71,
 "windows": [{"start": 0.0, "probability_fake": 0.9969}, {"start": 2.0, "probability_fake": 0.9969},
             {"start": 4.0, "probability_fake": 0.9931}, {"start": 4.71, "probability_fake": 0.9966}]}
```

"Uncertain" means an estimate between about 8% and 57%. A one-minute recording takes about 5 seconds on a desktop CPU (Ryzen 7 7700X). At most 2 minutes of a file are read, and 15 windows spread across them are judged.

It reads wav, flac, mp3 and ogg/opus directly, and other formats such as m4a if ffmpeg is installed. For browser calls, set `DVD_ORIGINS` to your site's address. The API does not store uploads. It has no login or rate limit, so add those before putting it online.

## Repository

| Path | Contents |
|---|---|
| `detector/` | The new detector: audio, model, training, scoring, prediction, API |
| `kaggle/` | Jobs that build the data and train on Kaggle GPUs |
| `results/v3/` | Scores for every model |
| `tests/` | `pytest tests/test_detector.py tests/test_inference.py` |
| `src/`, `requirements-legacy.txt` | The original TensorFlow CNN, kept as the baseline |
| `paper/` | [`report.tex`](paper/report.tex), the engineering report on this version, and an older unfinished draft about the CNN |

## Data and licences

Trained on ASVspoof 2019 LA, ASVspoof 5, CVoiceFake (CC BY 4.0), ODSS (CC BY-SA 4.0) and MLAAD-tiny (CC BY-NC 4.0). MLAAD's licence covers training, so **the released model is for non-commercial use only**. Calibrated with [garystafford/deepfake-audio-detection](https://huggingface.co/datasets/garystafford/deepfake-audio-detection) (CC BY 4.0). The code is under the [MIT licence](LICENSE).

## Team

[Harshil](https://github.com/harshil-sri) and [Mrigank](https://github.com/mrigank-rana). It began as a college project.
