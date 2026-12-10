# DeepRTTY - a ML-based decoder for amateur-radio RTTY mode

DeepRTTY is a ML-based decoder for amateur-radio RTTY mode. This repository contains the inference model, minimal Python and Node.js implementations, and a reproducible comparison with conventional RTTY demodulators.

## Receiving audio

The wanted RTTY signal must already be centered at 800 Hz, 45.45-baud, 170 Hz-shift FSK. Pipe mono 3,200 samples/s s16le PCM to the Python or Node.js stream receiver:

```bash
cd examples/python
ffmpeg -i input.wav -ac 1 -ar 3200 -f s16le - | python rtty_stream.py
```

or

```bash
cd examples/nodejs
ffmpeg -i input.wav -ac 1 -ar 3200 -f s16le - | node rtty_stream.mjs
```

## Benchmark

The default comparison builds pinned upstream receiver cores with headless audio and raw-code adapters. Python handles signal generation, sample-rate conversion, and scoring. These are receiver-core measurements; GUI applications and audio device handling are excluded.

All receivers process the same deterministic 30-second signals.
The test uses centered 45.45-baud/170 Hz RTTY in white noise, with SNR referenced to a 2,500 Hz noise bandwidth, evaluated on two text suites:

- **Standard RTTY macros** (`cer_by_snr.csv`): typical amateur-radio RTTY macros with randomized callsigns, serial numbers, names, and QTHs, where sequence models can benefit from macro structure and repeated tokens.
- **Uniform random A-Z** (`cer_by_snr_random.csv`): independent uniform random uppercase letters with no language context, isolating pure physical demodulation and bit-grid synchronization.

#### Standard RTTY macros

| Raw ITA2 CER | DeepRTTY | fldigi C++ | minimodem C | MMTTY C++ |
| --- | ---: | ---: | ---: | ---: |
| 10% | -13.93 dB | -7.54 dB | -6.41 dB | -6.61 dB |
| 5% | -12.42 dB | -6.59 dB | -5.29 dB | -5.75 dB |

At 10% CER on standard macros, DeepRTTY gained approximately 6.4 dB over fldigi, 7.5 dB over minimodem, and 7.3 dB over MMTTY.

#### Uniform random A-Z (no language context)

| Raw ITA2 CER | DeepRTTY | fldigi C++ | minimodem C | MMTTY C++ |
| --- | ---: | ---: | ---: | ---: |
| 10% | -10.19 dB | -7.37 dB | -6.38 dB | -6.47 dB |
| 5% | -9.05 dB | -6.50 dB | -5.47 dB | -5.46 dB |

Even with zero language context, DeepRTTY gained approximately 2.8 dB over fldigi, 3.8 dB over minimodem, and 3.7 dB over MMTTY at 10% CER.

```bash
cd benchmarks
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/build.py --bootstrap-fftw
python run_benchmark.py
```

![RTTY CER versus SNR, native receiver cores](benchmarks/results/cer_by_snr.png)

## License

MIT. See [LICENSE](LICENSE). The benchmark upstream sources and adapters in
`benchmarks/src` retain their own licenses (GPL/LGPL, per their SPDX headers);
see [THIRD_PARTY_NOTICES.md](benchmarks/THIRD_PARTY_NOTICES.md).
