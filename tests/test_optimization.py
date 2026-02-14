"""
Tests for optimization module.
"""

import pytest
import math
from dia_enhanced.optimization import (
    GenerationOptimizer,
    SamplingOptimizer,
    CacheOptimizer,
    MemoryOptimizer,
    BatchOptimizer
)


# Test fixtures
@pytest.fixture
def dia_encoder_config():
    """Standard Dia encoder configuration."""
    return {
        "hidden_size": 1024,
        "num_hidden_layers": 12,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 64,
        "intermediate_size": 4096,
        "max_position_embeddings": 1024,
        "vocab_size": 256
    }


@pytest.fixture
def dia_decoder_config():
    """Standard Dia decoder configuration."""
    return {
        "hidden_size": 2048,
        "num_hidden_layers": 18,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 8192,
        "max_position_embeddings": 3072,
        "vocab_size": 1028,
        "num_channels": 9
    }


@pytest.fixture
def dia_model_config(dia_encoder_config, dia_decoder_config):
    """Combined Dia model configuration."""
    return {
        "encoder": dia_encoder_config,
        "decoder": dia_decoder_config
    }


# GenerationOptimizer Tests
class TestGenerationOptimizer:
    def test_optimize_for_quality(self):
        optimizer = GenerationOptimizer()
        config = optimizer.optimize_for_quality()

        assert "temperature" in config
        assert "top_p" in config
        assert "top_k" in config
        assert "cfg_scale" in config
        assert config["use_cfg"] is True
        assert 0.0 < config["temperature"] <= 1.0
        assert config["cfg_scale"] >= 2.0

    def test_optimize_for_quality_with_base_config(self):
        optimizer = GenerationOptimizer()
        base = {"custom_param": 123}
        config = optimizer.optimize_for_quality(base)

        assert config["custom_param"] == 123
        assert "temperature" in config

    def test_optimize_for_speed(self):
        optimizer = GenerationOptimizer()
        config = optimizer.optimize_for_speed()

        assert config["use_cfg"] is False
        assert config["max_tokens"] < 2048
        assert "temperature" in config

    def test_optimize_for_dialogue(self):
        optimizer = GenerationOptimizer()
        config = optimizer.optimize_for_dialogue(num_speakers=2)

        assert config["num_speakers"] == 2
        assert "cfg_scale" in config
        assert config["use_cfg"] is True

    def test_optimize_for_dialogue_multiple_speakers(self):
        optimizer = GenerationOptimizer()
        config_2 = optimizer.optimize_for_dialogue(num_speakers=2)
        config_4 = optimizer.optimize_for_dialogue(num_speakers=4)

        # CFG should increase with more speakers
        assert config_4["cfg_scale"] > config_2["cfg_scale"]

    def test_analyze_parameter_impact_temperature(self):
        optimizer = GenerationOptimizer()
        temps = [0.3, 0.7, 1.0, 1.5]
        results = optimizer.analyze_parameter_impact("temperature", temps)

        assert len(results) == 4
        assert all("quality_score" in r for r in results)
        assert all("diversity_score" in r for r in results)

    def test_analyze_parameter_impact_top_p(self):
        optimizer = GenerationOptimizer()
        top_ps = [0.7, 0.9, 0.95]
        results = optimizer.analyze_parameter_impact("top_p", top_ps)

        assert len(results) == 3
        assert all(r["parameter"] == "top_p" for r in results)

    def test_analyze_parameter_impact_cfg_scale(self):
        optimizer = GenerationOptimizer()
        cfg_scales = [1.5, 2.5, 3.5]
        results = optimizer.analyze_parameter_impact("cfg_scale", cfg_scales)

        assert len(results) == 3
        # Higher CFG should have lower diversity
        assert results[2]["diversity_score"] < results[0]["diversity_score"]

    def test_suggest_max_tokens_by_text_length(self):
        optimizer = GenerationOptimizer()
        text = "Hello world, this is a test." * 10
        result = optimizer.suggest_max_tokens(text)

        assert result["suggested_max_tokens"] > 256
        assert result["text_length"] == len(text)
        assert "estimated_duration_seconds" in result

    def test_suggest_max_tokens_by_duration(self):
        optimizer = GenerationOptimizer()
        text = "Short text"
        result = optimizer.suggest_max_tokens(text, target_duration_seconds=5.0)

        assert result["target_duration_seconds"] == 5.0
        assert result["suggested_max_tokens"] > 0
        # Verify clamping to max
        assert result["suggested_max_tokens"] <= 3072


# SamplingOptimizer Tests
class TestSamplingOptimizer:
    def test_analyze_temperature_range(self):
        optimizer = SamplingOptimizer()
        results = optimizer.analyze_temperature_range(min_temp=0.5, max_temp=1.5, steps=5)

        assert len(results) == 5
        assert results[0]["temperature"] == 0.5
        assert results[-1]["temperature"] == 1.5
        # Diversity should increase with temperature
        assert results[-1]["diversity_score"] > results[0]["diversity_score"]

    def test_analyze_temperature_range_single_step(self):
        optimizer = SamplingOptimizer()
        results = optimizer.analyze_temperature_range(min_temp=0.7, max_temp=0.7, steps=1)

        assert len(results) == 1
        assert results[0]["temperature"] == 0.7

    def test_optimize_top_p_top_k(self):
        optimizer = SamplingOptimizer()
        result = optimizer.optimize_top_p_top_k(top_p=0.9, top_k=100, vocab_size=1028)

        assert "optimized_top_p" in result
        assert "optimized_top_k" in result
        assert "effective_sampling_size" in result
        assert result["vocab_size"] == 1028

    def test_optimize_top_p_top_k_restrictive(self):
        optimizer = SamplingOptimizer()
        result = optimizer.optimize_top_p_top_k(top_p=0.5, top_k=10, vocab_size=1028)

        # Should recommend increasing restrictive params
        assert result["optimized_top_k"] >= 10
        assert result["optimized_top_p"] >= 0.5

    def test_analyze_cfg_scale(self):
        optimizer = SamplingOptimizer()
        result = optimizer.analyze_cfg_scale(cfg_scale=2.5, num_steps=5)

        assert result["current_cfg_scale"] == 2.5
        assert len(result["analysis"]) == 5
        assert all("compute_multiplier" in pt for pt in result["analysis"])

    def test_suggest_sampling_strategy_narration(self):
        optimizer = SamplingOptimizer()
        result = optimizer.suggest_sampling_strategy("narration")

        assert result["use_case"] == "narration"
        assert "temperature" in result
        assert "cfg_scale" in result

    def test_suggest_sampling_strategy_dialogue(self):
        optimizer = SamplingOptimizer()
        result = optimizer.suggest_sampling_strategy("dialogue")

        assert result["use_case"] == "dialogue"
        assert result["temperature"] > 0.0

    def test_suggest_sampling_strategy_voice_clone(self):
        optimizer = SamplingOptimizer()
        result = optimizer.suggest_sampling_strategy("voice_clone")

        # Voice cloning should be conservative
        assert result["temperature"] < 0.8
        assert result["cfg_scale"] > 3.0

    def test_suggest_sampling_strategy_unknown(self):
        optimizer = SamplingOptimizer()
        result = optimizer.suggest_sampling_strategy("unknown_use_case")

        # Should return default strategy
        assert "temperature" in result
        assert "reasoning" in result

    def test_estimate_sampling_diversity(self):
        optimizer = SamplingOptimizer()
        result = optimizer.estimate_sampling_diversity(
            temperature=0.8, top_p=0.9, top_k=100, vocab_size=1028
        )

        assert "diversity_score" in result
        assert "estimated_entropy" in result
        assert result["effective_vocab_size"] <= result["vocab_size"]


# CacheOptimizer Tests
class TestCacheOptimizer:
    def test_estimate_cache_size(self):
        optimizer = CacheOptimizer()
        result = optimizer.estimate_cache_size(
            batch_size=2,
            num_layers=12,
            num_heads=16,
            head_dim=64,
            max_len=1024,
            dtype_bytes=4
        )

        assert result["total_mb"] > 0
        assert result["total_gb"] > 0
        assert result["per_layer_mb"] > 0

    def test_estimate_cache_size_scaling(self):
        optimizer = CacheOptimizer()
        result_b1 = optimizer.estimate_cache_size(
            batch_size=1, num_layers=12, num_heads=16, head_dim=64, max_len=1024, dtype_bytes=4
        )
        result_b2 = optimizer.estimate_cache_size(
            batch_size=2, num_layers=12, num_heads=16, head_dim=64, max_len=1024, dtype_bytes=4
        )

        # Doubling batch size should double memory
        assert abs(result_b2["total_mb"] - result_b1["total_mb"] * 2) < 0.1

    def test_optimize_cache_allocation(self, dia_encoder_config, dia_decoder_config):
        optimizer = CacheOptimizer()
        result = optimizer.optimize_cache_allocation(
            encoder_config=dia_encoder_config,
            decoder_config=dia_decoder_config,
            batch_size=2,
            max_tokens=2048
        )

        assert "encoder_cache_mb" in result
        assert "decoder_cache_mb" in result
        assert "total_cache_mb" in result
        # Decoder should dominate
        assert result["decoder_cache_mb"] > result["encoder_cache_mb"]

    def test_suggest_cache_strategy(self, dia_model_config):
        optimizer = CacheOptimizer()
        result = optimizer.suggest_cache_strategy(
            available_memory_gb=16.0,
            model_config=dia_model_config
        )

        assert "recommended_strategy" in result
        assert "recommended_config" in result
        assert len(result["all_strategies"]) >= 3

    def test_analyze_cache_utilization_high(self):
        optimizer = CacheOptimizer()
        result = optimizer.analyze_cache_utilization(
            actual_len=900, max_len=1024, batch_size=2
        )

        assert result["utilization_ratio"] > 0.8
        assert result["efficiency_score"] > 8.0

    def test_analyze_cache_utilization_low(self):
        optimizer = CacheOptimizer()
        result = optimizer.analyze_cache_utilization(
            actual_len=200, max_len=1024, batch_size=2
        )

        assert result["utilization_ratio"] < 0.3
        assert result["wasted_positions"] > 0

    def test_compare_cache_strategies(self):
        optimizer = CacheOptimizer()
        configs = [
            {"batch_size": 1, "num_layers": 12, "num_heads": 16, "head_dim": 64, "max_len": 1024},
            {"batch_size": 2, "num_layers": 12, "num_heads": 16, "head_dim": 64, "max_len": 1024},
            {"batch_size": 1, "num_layers": 12, "num_heads": 16, "head_dim": 64, "max_len": 2048}
        ]
        results = optimizer.compare_cache_strategies(configs)

        assert len(results) == 3
        # Should be sorted by cache size
        assert results[0]["cache_mb"] <= results[1]["cache_mb"]


# MemoryOptimizer Tests
class TestMemoryOptimizer:
    def test_estimate_model_memory(self, dia_encoder_config, dia_decoder_config):
        optimizer = MemoryOptimizer()
        result = optimizer.estimate_model_memory(
            encoder_config=dia_encoder_config,
            decoder_config=dia_decoder_config,
            dtype_bytes=4
        )

        assert result["total_params"] > 0
        assert result["encoder_params"] > 0
        assert result["decoder_params"] > 0
        assert result["total_mb"] > 0
        # Decoder should be larger
        assert result["decoder_mb"] > result["encoder_mb"]

    def test_estimate_model_memory_float16(self, dia_encoder_config, dia_decoder_config):
        optimizer = MemoryOptimizer()
        result_f32 = optimizer.estimate_model_memory(
            dia_encoder_config, dia_decoder_config, dtype_bytes=4
        )
        result_f16 = optimizer.estimate_model_memory(
            dia_encoder_config, dia_decoder_config, dtype_bytes=2
        )

        # Float16 should be half the size
        assert abs(result_f16["total_mb"] - result_f32["total_mb"] / 2) < 1.0

    def test_estimate_inference_memory(self, dia_model_config):
        optimizer = MemoryOptimizer()
        result = optimizer.estimate_inference_memory(
            model_config=dia_model_config,
            batch_size=2,
            text_len=256,
            max_audio_tokens=1024
        )

        assert "peak_memory_mb" in result
        assert "model_memory_mb" in result
        assert "cache_memory_mb" in result
        assert "activations_memory_mb" in result
        assert "breakdown_pct" in result

    def test_suggest_batch_size(self, dia_model_config):
        optimizer = MemoryOptimizer()
        result = optimizer.suggest_batch_size(
            available_memory_gb=16.0,
            model_config=dia_model_config,
            max_tokens=2048
        )

        assert result["recommended_batch_size"] >= 1
        assert result["memory_utilization"] <= 100

    def test_suggest_batch_size_limited_memory(self, dia_model_config):
        optimizer = MemoryOptimizer()
        result = optimizer.suggest_batch_size(
            available_memory_gb=4.0,
            model_config=dia_model_config,
            max_tokens=2048
        )

        # Should recommend batch_size=1 with very limited memory
        assert result["recommended_batch_size"] == 1
        assert result["memory_utilization"] > 0

    def test_analyze_memory_bottlenecks(self, dia_model_config):
        optimizer = MemoryOptimizer()
        result = optimizer.analyze_memory_bottlenecks(
            model_config=dia_model_config,
            batch_size=2
        )

        assert isinstance(result, list)
        assert len(result) > 0
        # Should identify multi-channel bottleneck
        assert any("channel" in b["component"].lower() for b in result)

    def test_optimize_dtype_for_speed(self):
        optimizer = MemoryOptimizer()
        result = optimizer.optimize_dtype(current_dtype="float32", target="speed")

        assert result["recommended_dtype"] in ["float16", "bfloat16"]
        assert result["memory_reduction_pct"] > 0

    def test_optimize_dtype_for_memory(self):
        optimizer = MemoryOptimizer()
        result = optimizer.optimize_dtype(current_dtype="float32", target="memory")

        assert result["memory_reduction_pct"] > 0
        assert "reasoning" in result

    def test_optimize_dtype_for_quality(self):
        optimizer = MemoryOptimizer()
        result = optimizer.optimize_dtype(current_dtype="float32", target="quality")

        assert result["recommended_dtype"] in ["bfloat16", "float32"]


# BatchOptimizer Tests
class TestBatchOptimizer:
    def test_calculate_optimal_batch_size(self, dia_model_config):
        optimizer = BatchOptimizer()
        texts = ["Hello world"] * 10
        result = optimizer.calculate_optimal_batch_size(
            texts=texts,
            max_memory_gb=16.0,
            model_config=dia_model_config
        )

        assert result["optimal_batch_size"] >= 1
        assert result["num_batches"] >= 1
        assert result["num_texts"] == 10

    def test_group_by_length(self):
        optimizer = BatchOptimizer()
        texts = [
            "short",
            "a bit longer text",
            "x",
            "medium length text here",
            "very very very long text that goes on and on"
        ]
        groups = optimizer.group_by_length(texts, num_groups=3)

        assert len(groups) <= 3
        assert sum(len(g) for g in groups) == len(texts)

    def test_group_by_length_single_group(self):
        optimizer = BatchOptimizer()
        texts = ["a", "bb", "ccc"]
        groups = optimizer.group_by_length(texts, num_groups=1)

        assert len(groups) == 1
        assert len(groups[0]) == 3

    def test_estimate_batch_speedup_batch1(self):
        optimizer = BatchOptimizer()
        result = optimizer.estimate_batch_speedup(batch_size=1, overhead_ratio=0.1)

        assert result["actual_speedup"] == 1.0
        assert result["efficiency_pct"] == 100.0

    def test_estimate_batch_speedup_batch8(self):
        optimizer = BatchOptimizer()
        result = optimizer.estimate_batch_speedup(batch_size=8, overhead_ratio=0.1)

        assert result["actual_speedup"] > 1.0
        assert result["actual_speedup"] < 8.0  # Less than theoretical due to overhead
        assert result["efficiency_pct"] < 100.0

    def test_analyze_padding_waste(self):
        optimizer = BatchOptimizer()
        texts = ["short", "a bit longer", "medium text", "long text here indeed"]
        result = optimizer.analyze_padding_waste(texts, max_len=1024)

        assert result["num_texts"] == 4
        assert result["efficiency_pct"] > 0
        assert result["wasted_tokens"] >= 0

    def test_analyze_padding_waste_empty(self):
        optimizer = BatchOptimizer()
        result = optimizer.analyze_padding_waste([], max_len=1024)

        assert result["num_texts"] == 0
        assert result["efficiency_pct"] == 0.0

    def test_suggest_batch_strategy_small_workload(self):
        optimizer = BatchOptimizer()
        result = optimizer.suggest_batch_strategy(num_texts=4, available_memory_gb=16.0)

        assert "recommended_strategy" in result
        assert result["recommended_config"]["batch_size"] >= 1

    def test_suggest_batch_strategy_large_workload(self):
        optimizer = BatchOptimizer()
        result = optimizer.suggest_batch_strategy(num_texts=32, available_memory_gb=16.0)

        assert len(result["all_strategies"]) >= 3
        assert result["recommended_config"]["batch_size"] >= 1


# Integration Tests
class TestIntegration:
    def test_full_quality_pipeline(self, dia_model_config):
        """Test complete quality-optimized pipeline."""
        gen_opt = GenerationOptimizer()
        samp_opt = SamplingOptimizer()
        mem_opt = MemoryOptimizer()

        # Get quality config
        gen_config = gen_opt.optimize_for_quality()

        # Analyze sampling
        diversity = samp_opt.estimate_sampling_diversity(
            temperature=gen_config["temperature"],
            top_p=gen_config["top_p"],
            top_k=gen_config["top_k"]
        )

        # Check memory requirements
        mem_req = mem_opt.estimate_inference_memory(
            model_config=dia_model_config,
            batch_size=1,
            text_len=256,
            max_audio_tokens=gen_config["max_tokens"]
        )

        assert diversity["diversity_score"] > 0
        assert mem_req["peak_memory_gb"] > 0

    def test_full_speed_pipeline(self, dia_model_config):
        """Test complete speed-optimized pipeline."""
        gen_opt = GenerationOptimizer()
        batch_opt = BatchOptimizer()

        # Get speed config
        gen_config = gen_opt.optimize_for_speed()

        # Calculate batch size
        texts = ["Test"] * 8
        batch_config = batch_opt.calculate_optimal_batch_size(
            texts=texts,
            max_memory_gb=16.0,
            model_config=dia_model_config
        )

        # Estimate speedup
        speedup = batch_opt.estimate_batch_speedup(
            batch_size=batch_config["optimal_batch_size"]
        )

        assert gen_config["use_cfg"] is False
        assert speedup["actual_speedup"] >= 1.0

    def test_cache_and_memory_consistency(self, dia_encoder_config, dia_decoder_config):
        """Verify cache and memory calculations are consistent."""
        cache_opt = CacheOptimizer()
        mem_opt = MemoryOptimizer()

        batch_size = 2
        max_tokens = 2048

        # Calculate cache
        cache_result = cache_opt.optimize_cache_allocation(
            encoder_config=dia_encoder_config,
            decoder_config=dia_decoder_config,
            batch_size=batch_size,
            max_tokens=max_tokens
        )

        # Calculate full memory
        model_config = {"encoder": dia_encoder_config, "decoder": dia_decoder_config}
        mem_result = mem_opt.estimate_inference_memory(
            model_config=model_config,
            batch_size=batch_size,
            text_len=256,
            max_audio_tokens=max_tokens
        )

        # Cache from memory estimate should match cache optimizer
        assert abs(mem_result["cache_memory_mb"] - cache_result["total_cache_mb"]) < 1.0
