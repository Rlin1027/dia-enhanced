"""Dia Enhanced - Analysis, Optimization & Benchmarking Tools for Dia TTS.

Enhanced toolkit for analyzing, optimizing, and benchmarking
the Dia text-to-speech model architecture and generation pipeline.
"""

from .analysis import (
    ArchitectureAnalyzer,
    AttentionAnalyzer,
    ConfigAnalyzer,
    DelayPatternAnalyzer,
    GenerationProfiler,
)
from .benchmark import (
    BatchBenchmark,
    BenchmarkReporter,
    GenerationBenchmark,
    MemoryBenchmark,
    QualityBenchmark,
)
from .optimization import (
    BatchOptimizer,
    CacheOptimizer,
    GenerationOptimizer,
    MemoryOptimizer,
    SamplingOptimizer,
)

__version__ = "1.0.0"

__all__ = [
    # Analysis
    "ArchitectureAnalyzer",
    "AttentionAnalyzer",
    "ConfigAnalyzer",
    "DelayPatternAnalyzer",
    "GenerationProfiler",
    # Optimization
    "GenerationOptimizer",
    "SamplingOptimizer",
    "CacheOptimizer",
    "MemoryOptimizer",
    "BatchOptimizer",
    # Benchmark
    "GenerationBenchmark",
    "QualityBenchmark",
    "MemoryBenchmark",
    "BatchBenchmark",
    "BenchmarkReporter",
]
