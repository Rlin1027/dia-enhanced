# Dia Enhanced

Enhanced analysis, optimization, and benchmarking toolkit for [Dia](https://github.com/nari-labs/dia) — a 1.6B parameter encoder-decoder text-to-speech model that generates ultra-realistic dialogue with nonverbal communication (laughter, coughing, etc.).

> **All original Dia source files are untouched.** Enhancements are added as a separate `dia_enhanced` package.

## Architecture Overview

Dia uses an encoder-decoder transformer architecture:
- **Encoder**: 12 layers, 1024 hidden dim, 16 attention heads, byte-level text tokenization (vocab 256)
- **Decoder**: 18 layers, 2048 hidden dim, 16 attention heads / 4 KV heads (GQA), 9-channel DAC audio codebooks (vocab 1028)
- **Special tokens**: BOS=1026, EOS=1024, PAD=1025
- **Delay pattern**: `[0, 8, 9, 10, 11, 12, 13, 14, 15]` for multi-channel audio generation
- **Classifier-Free Guidance (CFG)**: Doubles batch for unconditional + conditional paths
- **Audio**: 44.1kHz sample rate, DAC codec with 9 codebooks

## Enhanced Modules

### 1. Analysis (`dia_enhanced.analysis`)

Deep architectural analysis of the Dia model configuration, attention mechanisms, delay patterns, and generation pipeline.

| Class | Description |
|-------|-------------|
| `ArchitectureAnalyzer` | Full model analysis — parameter estimation, encoder/decoder comparison, bottleneck identification |
| `AttentionAnalyzer` | Attention mechanism analysis — GQA efficiency, self vs. cross attention, memory estimation |
| `ConfigAnalyzer` | Configuration validation, comparison, improvement suggestions, memory estimation |
| `DelayPatternAnalyzer` | Delay pattern analysis — overhead estimation, alternative pattern generation, effective length calculation |
| `GenerationProfiler` | Generation pipeline profiling — timing estimation, sampling analysis, audio duration prediction |

```python
from dia_enhanced import ArchitectureAnalyzer, DelayPatternAnalyzer

analyzer = ArchitectureAnalyzer()
report = analyzer.analyze_model()
print(f"Total parameters: {report['total_parameters']:,}")
print(f"Encoder: {report['encoder']['total_params']:,}")
print(f"Decoder: {report['decoder']['total_params']:,}")

delay = DelayPatternAnalyzer()
analysis = delay.analyze_pattern([0, 8, 9, 10, 11, 12, 13, 14, 15])
print(f"Max delay: {analysis['max_delay']} steps")
print(f"Overhead ratio: {analysis['overhead_ratio']:.2%}")
```

### 2. Optimization (`dia_enhanced.optimization`)

Parameter tuning and resource optimization for inference quality, speed, and memory usage.

| Class | Description |
|-------|-------------|
| `GenerationOptimizer` | Quality/speed/dialogue optimization presets, parameter impact analysis |
| `SamplingOptimizer` | Temperature, top-p/top-k analysis, CFG scale optimization, diversity estimation |
| `CacheOptimizer` | KV cache sizing, allocation strategies, utilization analysis |
| `MemoryOptimizer` | Model/inference memory estimation, batch size suggestions, dtype optimization |
| `BatchOptimizer` | Optimal batch size calculation, length-based grouping, padding waste analysis |

```python
from dia_enhanced import GenerationOptimizer, MemoryOptimizer

gen_opt = GenerationOptimizer()
quality_params = gen_opt.optimize_for_quality()
speed_params = gen_opt.optimize_for_speed()

mem_opt = MemoryOptimizer()
memory = mem_opt.estimate_model_memory(dtype="float16")
print(f"Model memory (fp16): {memory['total_gb']:.2f} GB")
max_batch = mem_opt.suggest_batch_size(available_memory_gb=8.0)
print(f"Suggested batch size: {max_batch['suggested_batch_size']}")
```

### 3. Benchmark (`dia_enhanced.benchmark`)

Comprehensive benchmarking framework for generation performance, quality metrics, memory usage, and batch processing.

| Class | Description |
|-------|-------------|
| `GenerationBenchmark` | Config comparison, real-time factor estimation, text length scaling analysis |
| `QualityBenchmark` | Sampling quality analysis, voice cloning quality estimation, dialogue quality scoring |
| `MemoryBenchmark` | Memory profiling, max batch size discovery, dtype comparison |
| `BatchBenchmark` | Batch size scaling, efficiency analysis, optimal batch discovery, strategy comparison |
| `BenchmarkReporter` | Full benchmark orchestration, summary generation, recommendations, metric export |

```python
from dia_enhanced import BenchmarkReporter

reporter = BenchmarkReporter()
results = reporter.run_full_benchmark(
    text="[S1] Hello, how are you? [S2] I'm doing great, thanks!"
)
summary = reporter.generate_summary(results)
recommendations = reporter.generate_recommendations(results, priority="speed")
print(f"Estimated RTF: {summary['generation']['estimated_rtf']:.2f}x")
```

## Installation

```bash
git clone https://github.com/Rlin1027/dia-enhanced.git
cd dia-enhanced
pip install -e .
```

## Testing

```bash
python3 -m pytest tests/ -v
```

172 tests across 3 modules:
- `test_analysis.py` — 56 tests
- `test_optimization.py` — 48 tests
- `test_benchmark.py` — 68 tests

## Project Structure

```
dia-enhanced/
├── dia/                    # Original Dia source (untouched)
│   ├── model.py            # Main Dia class (1.6B encoder-decoder TTS)
│   ├── config.py           # Pydantic model configuration
│   ├── audio.py            # Delay pattern operations
│   ├── state.py            # KV cache & inference state
│   └── layers.py           # Transformer layers
├── dia_enhanced/           # Enhancement package
│   ├── __init__.py         # 15 classes exported
│   ├── analysis.py         # Architecture & generation analysis
│   ├── optimization.py     # Parameter & resource optimization
│   └── benchmark.py        # Performance benchmarking
├── tests/
│   ├── test_analysis.py    # 56 tests
│   ├── test_optimization.py # 48 tests
│   └── test_benchmark.py   # 68 tests
└── README_ENHANCED.md
```

## Credits

- **Original**: [nari-labs/dia](https://github.com/nari-labs/dia) — Dia: A TTS model capable of generating ultra-realistic dialogue
- **Enhanced by**: [Rlin1027](https://github.com/Rlin1027) with analysis, optimization, and benchmarking toolkit
