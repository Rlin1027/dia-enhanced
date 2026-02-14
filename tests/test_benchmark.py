"""Comprehensive tests for benchmark module."""

import pytest
from dia_enhanced.benchmark import (
    GenerationBenchmark,
    QualityBenchmark,
    MemoryBenchmark,
    BatchBenchmark,
    BenchmarkReporter
)


# Realistic Dia model config
DIA_CONFIG = {
    "encoder": {
        "hidden_size": 1024,
        "num_hidden_layers": 12,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 128,
        "intermediate_size": 4096,
        "max_position_embeddings": 1024,
        "vocab_size": 256
    },
    "decoder": {
        "hidden_size": 2048,
        "num_hidden_layers": 18,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 8192,
        "max_position_embeddings": 3072,
        "vocab_size": 1028,
        "num_channels": 9
    },
    "delay_pattern": [0, 8, 9, 10, 11, 12, 13, 14, 15],
    "sample_rate": 44100,
    "sample_rate_ratio": 512
}


class TestGenerationBenchmark:
    """Test GenerationBenchmark class."""

    def test_benchmark_config_basic(self):
        """Test basic config benchmarking."""
        bench = GenerationBenchmark()
        result = bench.benchmark_config(100, 1024, 1, 86.0)

        assert "text_len" in result
        assert "max_tokens" in result
        assert "batch_size" in result
        assert "estimated_time" in result
        assert "audio_duration" in result
        assert "rtf" in result
        assert "throughput" in result
        assert "rating" in result

        assert result["text_len"] == 100
        assert result["max_tokens"] == 1024
        assert result["batch_size"] == 1

    def test_benchmark_config_batch_scaling(self):
        """Test that batch size scales generation time."""
        bench = GenerationBenchmark()
        result1 = bench.benchmark_config(100, 1024, 1)
        result2 = bench.benchmark_config(100, 1024, 4)

        # Batch size 4 should take ~4x longer
        assert result2["estimated_time"] > result1["estimated_time"] * 3.5

    def test_benchmark_config_invalid_inputs(self):
        """Test invalid input handling."""
        bench = GenerationBenchmark()

        with pytest.raises(ValueError):
            bench.benchmark_config(0, 1024, 1)

        with pytest.raises(ValueError):
            bench.benchmark_config(100, -1, 1)

        with pytest.raises(ValueError):
            bench.benchmark_config(100, 1024, 0)

        with pytest.raises(ValueError):
            bench.benchmark_config(100, 1024, 1, -1.0)

    def test_compare_configs_sorting(self):
        """Test config comparison and sorting."""
        bench = GenerationBenchmark()
        configs = [
            {"text_len": 100, "max_tokens": 3072, "batch_size": 1},
            {"text_len": 100, "max_tokens": 1024, "batch_size": 1},
            {"text_len": 100, "max_tokens": 2048, "batch_size": 1}
        ]

        results = bench.compare_configs(configs)

        # Should be sorted by RTF (ascending) - lower RTF is better
        assert len(results) == 3
        # Verify sorting: first should have lowest RTF, last should have highest RTF
        assert results[0]["rtf"] <= results[1]["rtf"] <= results[2]["rtf"]

    def test_compare_configs_empty(self):
        """Test empty config list."""
        bench = GenerationBenchmark()
        results = bench.compare_configs([])
        assert results == []

    def test_estimate_rtf_basic(self):
        """Test RTF estimation."""
        bench = GenerationBenchmark()
        result = bench.estimate_rtf(1.0, 10.0)

        assert result["rtf"] == 0.1
        assert result["speedup"] == 10.0
        # RTF 0.1 is "good" (< 0.5) not "excellent" (< 0.1 is excellent)
        assert result["rating"] in ["excellent", "good"]
        assert result["is_realtime"] is True

    def test_estimate_rtf_slow(self):
        """Test RTF for slow generation."""
        bench = GenerationBenchmark()
        result = bench.estimate_rtf(15.0, 10.0)

        assert result["rtf"] == 1.5
        assert result["speedup"] < 1.0
        assert result["rating"] == "slow"
        assert result["is_realtime"] is False

    def test_estimate_rtf_invalid(self):
        """Test RTF with invalid inputs."""
        bench = GenerationBenchmark()

        with pytest.raises(ValueError):
            bench.estimate_rtf(0, 10.0)

        with pytest.raises(ValueError):
            bench.estimate_rtf(10.0, -5.0)

    def test_benchmark_text_lengths_basic(self):
        """Test text length benchmarking."""
        bench = GenerationBenchmark()
        texts = ["Hello", "World is great", "This is a longer text example"]

        result = bench.benchmark_text_lengths(texts, 2048)

        assert result["count"] == 3
        assert result["min_len"] == 5
        assert result["max_len"] == 29
        assert result["mean_len"] > 0
        assert result["median_len"] > 0
        assert result["total_chars"] == 5 + 14 + 29

    def test_benchmark_text_lengths_empty(self):
        """Test empty text list."""
        bench = GenerationBenchmark()
        result = bench.benchmark_text_lengths([], 1024)

        assert result["count"] == 0
        assert result["total_chars"] == 0

    def test_benchmark_text_lengths_single(self):
        """Test single text."""
        bench = GenerationBenchmark()
        result = bench.benchmark_text_lengths(["Single text"], 1024)

        assert result["count"] == 1
        assert result["mean_len"] == result["median_len"]

    def test_generate_benchmark_report(self):
        """Test benchmark report generation."""
        bench = GenerationBenchmark()
        results = [
            bench.benchmark_config(100, 1024, 1),
            bench.benchmark_config(100, 2048, 1),
            bench.benchmark_config(100, 3072, 1)
        ]

        report = bench.generate_benchmark_report(results)

        assert "summary" in report
        assert "rankings" in report
        assert "recommendations" in report
        assert "best_config" in report
        assert "worst_config" in report
        assert len(report["rankings"]) == 3

    def test_generate_benchmark_report_empty(self):
        """Test report with no results."""
        bench = GenerationBenchmark()
        report = bench.generate_benchmark_report([])

        assert "summary" in report
        assert report["rankings"] == []


class TestQualityBenchmark:
    """Test QualityBenchmark class."""

    def test_analyze_sampling_quality_optimal(self):
        """Test optimal sampling config."""
        bench = QualityBenchmark()
        result = bench.analyze_sampling_quality(0.85, 0.9, 100, 2.0)

        assert "quality_score" in result
        assert "diversity_score" in result
        assert "stability_score" in result
        assert "overall_rating" in result
        assert result["temperature"] == 0.85
        assert result["overall_rating"] in ["excellent", "good", "fair"]

    def test_analyze_sampling_quality_extreme_temp(self):
        """Test extreme temperature."""
        bench = QualityBenchmark()
        result = bench.analyze_sampling_quality(2.0, 0.9, 100, 2.0)

        # Temperature 2.0 is high but not extremely penalized, diversity should be high
        assert result["quality_score"] > 0  # Still has some quality
        assert result["diversity_score"] > 0.5  # High diversity

    def test_compare_sampling_configs(self):
        """Test sampling config comparison."""
        bench = QualityBenchmark()
        configs = [
            {"temperature": 0.85, "top_p": 0.9, "top_k": 100, "cfg_scale": 2.0},
            {"temperature": 1.5, "top_p": 0.95, "top_k": 250, "cfg_scale": 3.0},
            {"temperature": 0.5, "top_p": 0.8, "top_k": 50, "cfg_scale": 1.5}
        ]

        results = bench.compare_sampling_configs(configs)

        assert len(results) == 3
        # Should be sorted by quality_score (descending)
        assert results[0]["quality_score"] >= results[-1]["quality_score"]

    def test_compare_sampling_configs_empty(self):
        """Test empty config list."""
        bench = QualityBenchmark()
        results = bench.compare_sampling_configs([])
        assert results == []

    def test_estimate_voice_clone_quality_good(self):
        """Test good voice clone config."""
        bench = QualityBenchmark()
        result = bench.estimate_voice_clone_quality(5.0, 150)

        assert "quality_estimate" in result
        assert "rating" in result
        assert "recommendations" in result
        assert result["prompt_duration"] == 5.0
        assert result["text_len"] == 150

    def test_estimate_voice_clone_quality_short_prompt(self):
        """Test short audio prompt."""
        bench = QualityBenchmark()
        result = bench.estimate_voice_clone_quality(1.5, 100)

        assert any("short" in r.lower() for r in result["recommendations"])

    def test_estimate_voice_clone_quality_long_text(self):
        """Test very long text."""
        bench = QualityBenchmark()
        result = bench.estimate_voice_clone_quality(8.0, 600)

        assert any("long" in r.lower() for r in result["recommendations"])

    def test_estimate_voice_clone_quality_invalid(self):
        """Test invalid inputs."""
        bench = QualityBenchmark()

        with pytest.raises(ValueError):
            bench.estimate_voice_clone_quality(-1.0, 100)

        with pytest.raises(ValueError):
            bench.estimate_voice_clone_quality(5.0, -50)

    def test_benchmark_dialogue_quality_single_speaker(self):
        """Test single speaker dialogue."""
        bench = QualityBenchmark()
        text = "[S1]Hello, how are you? [S1]I'm doing well, thanks!"

        result = bench.benchmark_dialogue_quality(text, 1)

        assert result["num_speakers"] == 1
        assert result["speaker_tags"] == 2
        assert "avg_utterance_len" in result

    def test_benchmark_dialogue_quality_dual_speaker(self):
        """Test dual speaker dialogue."""
        bench = QualityBenchmark()
        text = "[S1]Hello there! [S2]Hi, how can I help you? [S1]I need some information."

        result = bench.benchmark_dialogue_quality(text, 2)

        assert result["num_speakers"] == 2
        assert result["speaker_tags"] == 3

    def test_benchmark_dialogue_quality_invalid_speakers(self):
        """Test invalid speaker count."""
        bench = QualityBenchmark()

        with pytest.raises(ValueError):
            bench.benchmark_dialogue_quality("text", 3)

        with pytest.raises(ValueError):
            bench.benchmark_dialogue_quality("text", 0)

    def test_get_quality_report_general(self):
        """Test quality report for general use case."""
        bench = QualityBenchmark()
        configs = [
            {"temperature": 0.8, "top_p": 0.9, "top_k": 100, "cfg_scale": 2.0}
        ]

        report = bench.get_quality_report(configs, "general")

        assert report["use_case"] == "general"
        assert "summary" in report
        assert "best_config" in report
        assert "recommendations" in report

    def test_get_quality_report_dialogue(self):
        """Test quality report for dialogue."""
        bench = QualityBenchmark()
        configs = [
            {"temperature": 0.85, "top_p": 0.9, "top_k": 100, "cfg_scale": 2.5}
        ]

        report = bench.get_quality_report(configs, "dialogue")

        assert report["use_case"] == "dialogue"
        assert any("dialogue" in r.lower() for r in report["recommendations"])

    def test_get_quality_report_voice_clone(self):
        """Test quality report for voice cloning."""
        bench = QualityBenchmark()
        configs = [
            {"temperature": 0.7, "top_p": 0.9, "top_k": 100, "cfg_scale": 3.0}
        ]

        report = bench.get_quality_report(configs, "voice_clone")

        assert report["use_case"] == "voice_clone"
        assert any("clone" in r.lower() or "cloning" in r.lower() for r in report["recommendations"])

    def test_get_quality_report_empty(self):
        """Test quality report with no configs."""
        bench = QualityBenchmark()
        report = bench.get_quality_report([], "general")

        assert "summary" in report
        assert report["recommendations"] == []


class TestMemoryBenchmark:
    """Test MemoryBenchmark class."""

    def test_benchmark_memory_usage_basic(self):
        """Test basic memory benchmarking."""
        bench = MemoryBenchmark()
        results = bench.benchmark_memory_usage(DIA_CONFIG, [1], [1024])

        assert len(results) == 1
        result = results[0]

        assert "batch_size" in result
        assert "max_tokens" in result
        assert "model_memory_gb" in result
        assert "activation_memory_gb" in result
        assert "kv_cache_memory_gb" in result
        assert "total_memory_gb" in result

    def test_benchmark_memory_usage_scaling(self):
        """Test memory scaling with batch size."""
        bench = MemoryBenchmark()
        results = bench.benchmark_memory_usage(DIA_CONFIG, [1, 4, 8], [2048])

        assert len(results) == 3
        # Memory should increase with batch size
        assert results[1]["total_memory_gb"] > results[0]["total_memory_gb"]
        assert results[2]["total_memory_gb"] > results[1]["total_memory_gb"]

    def test_benchmark_memory_usage_tokens(self):
        """Test memory scaling with token count."""
        bench = MemoryBenchmark()
        results = bench.benchmark_memory_usage(DIA_CONFIG, [1], [1024, 2048, 3072])

        assert len(results) == 3
        # Memory should increase with max_tokens
        assert results[1]["total_memory_gb"] > results[0]["total_memory_gb"]
        assert results[2]["total_memory_gb"] > results[1]["total_memory_gb"]

    def test_find_max_batch_size_sufficient_memory(self):
        """Test finding max batch size with sufficient memory."""
        bench = MemoryBenchmark()
        result = bench.find_max_batch_size(DIA_CONFIG, 24.0, 3072)

        assert result["status"] == "ok"
        assert result["max_batch_size"] >= 1
        assert result["used_memory_gb"] <= result["available_memory_gb"]

    def test_find_max_batch_size_limited_memory(self):
        """Test with very limited memory."""
        bench = MemoryBenchmark()
        result = bench.find_max_batch_size(DIA_CONFIG, 4.0, 3072)

        # Should still find a valid batch size (likely 1)
        assert result["max_batch_size"] >= 1 or result["status"] == "insufficient_memory"

    def test_find_max_batch_size_insufficient_memory(self):
        """Test with insufficient memory."""
        bench = MemoryBenchmark()
        result = bench.find_max_batch_size(DIA_CONFIG, 0.5, 3072)

        assert result["status"] == "insufficient_memory"
        assert result["max_batch_size"] == 0
        assert "required_memory_gb" in result

    def test_find_max_batch_size_invalid(self):
        """Test invalid memory input."""
        bench = MemoryBenchmark()

        with pytest.raises(ValueError):
            bench.find_max_batch_size(DIA_CONFIG, 0, 3072)

        with pytest.raises(ValueError):
            bench.find_max_batch_size(DIA_CONFIG, -5.0, 3072)

    def test_compare_dtypes(self):
        """Test dtype comparison."""
        bench = MemoryBenchmark()
        results = bench.compare_dtypes(DIA_CONFIG, 1, 2048)

        assert len(results) == 3
        dtypes = [r["dtype"] for r in results]
        assert "float32" in dtypes
        assert "float16" in dtypes
        assert "bfloat16" in dtypes

        # float16/bfloat16 should use ~50% of float32 memory
        fp32 = next(r for r in results if r["dtype"] == "float32")
        fp16 = next(r for r in results if r["dtype"] == "float16")

        assert fp16["total_memory_gb"] < fp32["total_memory_gb"]
        assert fp16["savings_vs_fp32"] > 40  # Should be close to 50%

    def test_estimate_peak_memory(self):
        """Test peak memory estimation."""
        bench = MemoryBenchmark()
        result = bench.estimate_peak_memory(DIA_CONFIG, 2, 200, 2048)

        assert "peak_memory_gb" in result
        assert "model_memory_gb" in result
        assert "encoder_memory_gb" in result
        assert "decoder_memory_gb" in result
        assert "kv_cache_memory_gb" in result
        assert "recommendation" in result

    def test_get_memory_report_basic(self):
        """Test memory report generation."""
        bench = MemoryBenchmark()
        report = bench.get_memory_report(DIA_CONFIG)

        assert "model_params" in report
        assert "results" in report
        assert "dtype_comparison" in report
        assert "recommendations" in report
        assert report["model_params"] > 1e9  # Should be ~1.6B

    def test_get_memory_report_with_target(self):
        """Test memory report with target budget."""
        bench = MemoryBenchmark()
        report = bench.get_memory_report(DIA_CONFIG, target_memory_gb=16.0)

        assert len(report["recommendations"]) > 0
        # Should mention max batch size
        assert any("batch" in r.lower() for r in report["recommendations"])


class TestBatchBenchmark:
    """Test BatchBenchmark class."""

    def test_benchmark_batch_sizes_basic(self):
        """Test batch size benchmarking."""
        bench = BatchBenchmark()
        results = bench.benchmark_batch_sizes(DIA_CONFIG, [1, 2, 4], 2048)

        assert len(results) == 3
        for result in results:
            assert "batch_size" in result
            assert "throughput" in result
            assert "efficiency" in result
            assert "tokens_per_second" in result

    def test_benchmark_batch_sizes_scaling(self):
        """Test throughput scaling with batch size."""
        bench = BatchBenchmark()
        results = bench.benchmark_batch_sizes(DIA_CONFIG, [1, 4, 8], 2048)

        # Larger batches should have higher throughput
        assert results[1]["throughput"] > results[0]["throughput"]
        assert results[2]["throughput"] > results[1]["throughput"]

    def test_analyze_batch_efficiency_perfect(self):
        """Test perfect batch efficiency (no padding)."""
        bench = BatchBenchmark()
        texts = ["text"] * 8
        result = bench.analyze_batch_efficiency(texts, 4)

        assert result["num_texts"] == 8
        assert result["batch_size"] == 4
        assert result["num_batches"] == 2
        assert result["padding_waste"] == 0.0
        assert result["utilization"] == 1.0

    def test_analyze_batch_efficiency_padding(self):
        """Test with padding waste."""
        bench = BatchBenchmark()
        texts = ["text"] * 10
        result = bench.analyze_batch_efficiency(texts, 8)

        assert result["num_batches"] == 2
        assert result["padding_waste"] > 0  # 6 empty slots out of 16
        assert result["utilization"] < 1.0

    def test_analyze_batch_efficiency_empty(self):
        """Test with empty text list."""
        bench = BatchBenchmark()
        result = bench.analyze_batch_efficiency([], 4)

        assert result["num_texts"] == 0
        assert result["num_batches"] == 0

    def test_analyze_batch_efficiency_variable_lengths(self):
        """Test with variable length texts."""
        bench = BatchBenchmark()
        texts = ["short", "medium length text", "very very long text here"]
        result = bench.analyze_batch_efficiency(texts, 2)

        assert "char_utilization" in result
        assert result["char_utilization"] <= 1.0

    def test_find_optimal_batch_size_basic(self):
        """Test finding optimal batch size."""
        bench = BatchBenchmark()
        texts = ["Sample text"] * 20

        result = bench.find_optimal_batch_size(DIA_CONFIG, texts, 16.0)

        assert "optimal_batch_size" in result
        assert "max_feasible_batch_size" in result
        assert "reasoning" in result
        assert result["optimal_batch_size"] >= 1

    def test_find_optimal_batch_size_empty_texts(self):
        """Test with no texts."""
        bench = BatchBenchmark()
        result = bench.find_optimal_batch_size(DIA_CONFIG, [], 16.0)

        assert result["optimal_batch_size"] == 1
        assert "No texts" in result["reasoning"]

    def test_compare_batch_strategies(self):
        """Test batch strategy comparison."""
        bench = BatchBenchmark()
        texts = ["text"] * 15
        strategies = [
            {"name": "small", "batch_size": 2},
            {"name": "medium", "batch_size": 4},
            {"name": "large", "batch_size": 8}
        ]

        results = bench.compare_batch_strategies(texts, strategies)

        assert len(results) == 3
        # Should be sorted by score (descending)
        assert results[0]["score"] >= results[-1]["score"]

    def test_compare_batch_strategies_empty(self):
        """Test with no strategies."""
        bench = BatchBenchmark()
        results = bench.compare_batch_strategies(["text"], [])
        assert results == []

    def test_get_batch_report_basic(self):
        """Test batch report generation."""
        bench = BatchBenchmark()
        texts = ["Sample text " * 5] * 10

        report = bench.get_batch_report(DIA_CONFIG, texts)

        assert "num_texts" in report
        assert "summary" in report
        assert "strategy_comparison" in report
        assert "recommendations" in report

    def test_get_batch_report_with_memory(self):
        """Test batch report with memory constraint."""
        bench = BatchBenchmark()
        texts = ["Sample text"] * 20

        report = bench.get_batch_report(DIA_CONFIG, texts, available_memory_gb=24.0)

        assert "Optimal batch size" in report["recommendations"][0]

    def test_get_batch_report_empty(self):
        """Test report with no texts."""
        bench = BatchBenchmark()
        report = bench.get_batch_report(DIA_CONFIG, [])

        assert report["summary"] == "No texts provided"


class TestBenchmarkReporter:
    """Test BenchmarkReporter class."""

    def test_run_full_benchmark_default(self):
        """Test full benchmark with defaults."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark(DIA_CONFIG)

        assert "generation" in results
        assert "quality" in results
        assert "memory" in results
        assert "batch" in results
        assert "model_config" in results

    def test_run_full_benchmark_custom(self):
        """Test full benchmark with custom inputs."""
        reporter = BenchmarkReporter()
        texts = ["Custom text " * 10] * 8
        batch_sizes = [1, 2, 4]

        results = reporter.run_full_benchmark(DIA_CONFIG, texts, batch_sizes)

        assert len(results["batch"]) == len(batch_sizes)

    def test_generate_summary_complete(self):
        """Test summary generation with complete results."""
        reporter = BenchmarkReporter()
        benchmark_results = reporter.run_full_benchmark(DIA_CONFIG)

        summary = reporter.generate_summary(benchmark_results)

        assert "best_rtf" in summary
        assert "best_quality_score" in summary
        assert "min_memory_gb" in summary
        assert "max_throughput" in summary
        assert "realtime_capable" in summary
        assert "summary" in summary

    def test_generate_summary_empty(self):
        """Test summary with empty results."""
        reporter = BenchmarkReporter()
        summary = reporter.generate_summary({})

        assert summary["best_rtf"] is None
        assert summary["best_quality_score"] is None

    def test_generate_recommendations_speed(self):
        """Test recommendations for speed optimization."""
        reporter = BenchmarkReporter()
        benchmark_results = reporter.run_full_benchmark(DIA_CONFIG)

        recs = reporter.generate_recommendations(benchmark_results, "speed")

        assert len(recs) >= 2
        assert any(r["category"] == "generation" for r in recs)
        assert any(r["category"] == "quality" for r in recs)

    def test_generate_recommendations_quality(self):
        """Test recommendations for quality optimization."""
        reporter = BenchmarkReporter()
        benchmark_results = reporter.run_full_benchmark(DIA_CONFIG)

        recs = reporter.generate_recommendations(benchmark_results, "quality")

        assert len(recs) >= 2
        assert any("quality" in r["category"] for r in recs)

    def test_generate_recommendations_memory(self):
        """Test recommendations for memory optimization."""
        reporter = BenchmarkReporter()
        benchmark_results = reporter.run_full_benchmark(DIA_CONFIG)

        recs = reporter.generate_recommendations(benchmark_results, "memory")

        assert len(recs) >= 2
        assert any("memory" in r["category"] or "batch" in r["category"] for r in recs)

    def test_generate_recommendations_balanced(self):
        """Test balanced recommendations."""
        reporter = BenchmarkReporter()
        benchmark_results = reporter.run_full_benchmark(DIA_CONFIG)

        recs = reporter.generate_recommendations(benchmark_results, "balanced")

        assert len(recs) >= 3

    def test_compare_models_basic(self):
        """Test model comparison."""
        reporter = BenchmarkReporter()

        small_config = DIA_CONFIG.copy()
        small_config["name"] = "dia-small"

        large_config = DIA_CONFIG.copy()
        large_config["decoder"]["num_hidden_layers"] = 24
        large_config["name"] = "dia-large"

        results = reporter.compare_models([small_config, large_config])

        assert len(results) == 2
        # Should be sorted by efficiency_score
        assert results[0]["efficiency_score"] >= results[-1]["efficiency_score"]

    def test_compare_models_empty(self):
        """Test with no models."""
        reporter = BenchmarkReporter()
        results = reporter.compare_models([])
        assert results == []

    def test_export_metrics_complete(self):
        """Test metrics export."""
        reporter = BenchmarkReporter()
        benchmark_results = reporter.run_full_benchmark(DIA_CONFIG)

        metrics = reporter.export_metrics(benchmark_results)

        assert "rtf_min" in metrics
        assert "rtf_max" in metrics
        assert "quality_score_max" in metrics
        assert "memory_gb_min" in metrics
        assert "throughput_max" in metrics
        assert "realtime_capable" in metrics
        assert "num_configs_tested" in metrics

    def test_export_metrics_values(self):
        """Test that exported metrics have valid values."""
        reporter = BenchmarkReporter()
        benchmark_results = reporter.run_full_benchmark(DIA_CONFIG)

        metrics = reporter.export_metrics(benchmark_results)

        # All values should be non-None
        for key, value in metrics.items():
            assert value is not None

        # Numeric checks
        assert metrics["rtf_min"] > 0
        assert metrics["rtf_max"] >= metrics["rtf_min"]
        assert 0 <= metrics["quality_score_max"] <= 1.0
        assert metrics["memory_gb_min"] > 0


class TestIntegration:
    """Integration tests combining multiple benchmark classes."""

    def test_full_workflow(self):
        """Test complete benchmarking workflow."""
        reporter = BenchmarkReporter()

        # Run full benchmark
        results = reporter.run_full_benchmark(DIA_CONFIG)

        # Generate summary
        summary = reporter.generate_summary(results)
        assert summary["realtime_capable"] is not None

        # Get recommendations
        recs = reporter.generate_recommendations(results, "balanced")
        assert len(recs) > 0

        # Export metrics
        metrics = reporter.export_metrics(results)
        assert len(metrics) > 0

    def test_custom_scenario_voice_clone(self):
        """Test voice cloning scenario."""
        quality_bench = QualityBenchmark()
        gen_bench = GenerationBenchmark()

        # Quality analysis for voice clone
        quality = quality_bench.estimate_voice_clone_quality(7.0, 250)
        assert quality["rating"] in ["excellent", "good", "fair", "poor"]

        # Generation benchmark
        gen_result = gen_bench.benchmark_config(250, 2500, 1)
        assert gen_result["rtf"] > 0

    def test_custom_scenario_dialogue(self):
        """Test dialogue generation scenario."""
        quality_bench = QualityBenchmark()

        text = "[S1]Hello there! [S2]Hi, how are you? [S1]Great, thanks!"
        dialogue_quality = quality_bench.benchmark_dialogue_quality(text, 2)

        assert dialogue_quality["num_speakers"] == 2
        assert dialogue_quality["speaker_tags"] == 3

    def test_memory_constrained_scenario(self):
        """Test memory-constrained scenario."""
        mem_bench = MemoryBenchmark()
        batch_bench = BatchBenchmark()

        # Find max batch size for 8GB GPU
        max_batch = mem_bench.find_max_batch_size(DIA_CONFIG, 8.0, 3072)

        if max_batch["status"] == "ok":
            # Benchmark that batch size
            batch_results = batch_bench.benchmark_batch_sizes(
                DIA_CONFIG,
                [max_batch["max_batch_size"]],
                3072
            )
            assert len(batch_results) == 1
