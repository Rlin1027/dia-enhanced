"""
Comprehensive tests for dia_enhanced.analysis module.

Tests all 5 analyzer classes with realistic Dia TTS configurations.
"""

import pytest
from dia_enhanced.analysis import (
    ArchitectureAnalyzer,
    AttentionAnalyzer,
    ConfigAnalyzer,
    DelayPatternAnalyzer,
    GenerationProfiler
)


# Realistic Dia encoder config
DIA_ENCODER_CONFIG = {
    'hidden_size': 1024,
    'num_hidden_layers': 12,
    'num_attention_heads': 16,
    'num_key_value_heads': 16,
    'intermediate_size': 4096,
    'vocab_size': 256,
    'max_position_embeddings': 1024
}

# Realistic Dia decoder config
DIA_DECODER_CONFIG = {
    'hidden_size': 2048,
    'num_hidden_layers': 18,
    'num_attention_heads': 16,
    'num_key_value_heads': 4,
    'intermediate_size': 8192,
    'vocab_size': 1028,
    'max_position_embeddings': 3072
}

# Dia delay pattern
DIA_DELAY_PATTERN = [0, 8, 9, 10, 11, 12, 13, 14, 15]


class TestArchitectureAnalyzer:
    """Test ArchitectureAnalyzer class."""

    def test_analyze_model(self):
        analyzer = ArchitectureAnalyzer()
        result = analyzer.analyze_model(DIA_ENCODER_CONFIG, DIA_DECODER_CONFIG)

        assert 'total_parameters' in result
        assert 'encoder_parameters' in result
        assert 'decoder_parameters' in result
        assert result['encoder_layers'] == 12
        assert result['decoder_layers'] == 18
        assert result['encoder_hidden_size'] == 1024
        assert result['decoder_hidden_size'] == 2048
        assert result['total_parameters'] > 0
        assert result['decoder_parameters'] > result['encoder_parameters']

    def test_compare_encoder_decoder(self):
        analyzer = ArchitectureAnalyzer()
        result = analyzer.compare_encoder_decoder(DIA_ENCODER_CONFIG, DIA_DECODER_CONFIG)

        assert 'parameter_ratio' in result
        assert 'hidden_size_ratio' in result
        assert 'layer_ratio' in result
        assert result['hidden_size_ratio'] == 2.0
        assert result['layer_ratio'] == 1.5
        assert result['decoder_percentage'] > 50

    def test_estimate_parameters(self):
        analyzer = ArchitectureAnalyzer()
        encoder_params = analyzer.estimate_parameters(DIA_ENCODER_CONFIG)
        decoder_params = analyzer.estimate_parameters(DIA_DECODER_CONFIG)

        assert encoder_params > 0
        assert decoder_params > 0
        assert decoder_params > encoder_params

    def test_estimate_parameters_empty_config(self):
        analyzer = ArchitectureAnalyzer()
        params = analyzer.estimate_parameters({})
        assert params == 0

    def test_get_architecture_summary(self):
        analyzer = ArchitectureAnalyzer()
        result = analyzer.get_architecture_summary(DIA_ENCODER_CONFIG, DIA_DECODER_CONFIG)

        assert 'analysis' in result
        assert 'comparison' in result
        assert 'bottlenecks' in result
        assert 'efficiency_score' in result
        assert 0 <= result['efficiency_score'] <= 100

    def test_identify_bottlenecks(self):
        analyzer = ArchitectureAnalyzer()
        bottlenecks = analyzer.identify_bottlenecks(DIA_ENCODER_CONFIG, DIA_DECODER_CONFIG)

        assert isinstance(bottlenecks, list)
        # Should identify hidden size mismatch
        assert any('mismatch' in b.lower() for b in bottlenecks)

    def test_identify_bottlenecks_small_encoder(self):
        analyzer = ArchitectureAnalyzer()
        small_encoder = DIA_ENCODER_CONFIG.copy()
        small_encoder['num_hidden_layers'] = 4
        bottlenecks = analyzer.identify_bottlenecks(small_encoder, DIA_DECODER_CONFIG)

        assert any('shallow encoder' in b.lower() for b in bottlenecks)

    def test_identify_bottlenecks_limited_context(self):
        analyzer = ArchitectureAnalyzer()
        limited_decoder = DIA_DECODER_CONFIG.copy()
        limited_decoder['max_position_embeddings'] = 1024
        bottlenecks = analyzer.identify_bottlenecks(DIA_ENCODER_CONFIG, limited_decoder)

        assert any('limited decoder context' in b.lower() for b in bottlenecks)


class TestAttentionAnalyzer:
    """Test AttentionAnalyzer class."""

    def test_analyze_attention_config(self):
        analyzer = AttentionAnalyzer()
        result = analyzer.analyze_attention_config(16, 4, 128, 2048)

        assert result['num_heads'] == 16
        assert result['num_kv_heads'] == 4
        assert result['head_dim'] == 128
        assert result['group_size'] == 4
        assert result['is_gqa'] is True
        assert result['is_mha'] is False
        assert result['is_mqa'] is False
        assert result['memory_savings_ratio'] == 4.0

    def test_analyze_attention_config_mha(self):
        analyzer = AttentionAnalyzer()
        result = analyzer.analyze_attention_config(16, 16, 64, 1024)

        assert result['is_gqa'] is False
        assert result['is_mha'] is True
        assert result['is_mqa'] is False
        assert result['memory_savings_ratio'] == 1.0

    def test_analyze_attention_config_mqa(self):
        analyzer = AttentionAnalyzer()
        result = analyzer.analyze_attention_config(16, 1, 64, 1024)

        # MQA with 1 KV head still counts as GQA in our implementation
        assert result['is_gqa'] is True  # num_kv_heads < num_heads and num_kv_heads > 0
        assert result['is_mha'] is False
        assert result['is_mqa'] is True
        assert result['memory_savings_ratio'] == 16.0

    def test_compare_self_cross_attention(self):
        analyzer = AttentionAnalyzer()
        result = analyzer.compare_self_cross_attention(DIA_DECODER_CONFIG)

        assert 'self_attention' in result
        assert 'cross_attention' in result
        assert 'memory_ratio' in result
        assert result['self_uses_gqa'] is True
        assert result['cross_uses_gqa'] is False

    def test_estimate_attention_memory(self):
        analyzer = AttentionAnalyzer()
        result = analyzer.estimate_attention_memory(1024, 1, 16, 128, 18)

        assert 'total_bytes' in result
        assert 'total_mb' in result
        assert 'total_gb' in result
        assert result['seq_len'] == 1024
        assert result['batch_size'] == 1
        assert result['num_layers'] == 18

    def test_analyze_gqa_efficiency(self):
        analyzer = AttentionAnalyzer()
        result = analyzer.analyze_gqa_efficiency(16, 4)

        assert result['group_size'] == 4
        assert result['memory_savings_ratio'] == 4.0
        assert result['is_gqa'] is True
        assert result['quality_tradeoff'] == 'low'

    def test_analyze_gqa_efficiency_large_group(self):
        analyzer = AttentionAnalyzer()
        result = analyzer.analyze_gqa_efficiency(16, 2)

        assert result['group_size'] == 8
        assert result['quality_tradeoff'] == 'medium'

    def test_get_attention_summary(self):
        analyzer = AttentionAnalyzer()
        result = analyzer.get_attention_summary(DIA_ENCODER_CONFIG, DIA_DECODER_CONFIG)

        assert 'encoder_attention' in result
        assert 'decoder_attention' in result
        assert 'decoder_gqa_analysis' in result
        assert 'memory_efficiency_score' in result
        assert 0 <= result['memory_efficiency_score'] <= 100


class TestConfigAnalyzer:
    """Test ConfigAnalyzer class."""

    def test_validate_config_valid(self):
        analyzer = ConfigAnalyzer()
        result = analyzer.validate_config(DIA_ENCODER_CONFIG)

        assert result['is_valid'] is True
        assert result['num_errors'] == 0

    def test_validate_config_missing_fields(self):
        analyzer = ConfigAnalyzer()
        result = analyzer.validate_config({})

        assert result['is_valid'] is False
        assert result['num_errors'] > 0
        assert len(result['errors']) > 0

    def test_validate_config_invalid_heads(self):
        analyzer = ConfigAnalyzer()
        bad_config = {
            'hidden_size': 1000,
            'num_hidden_layers': 12,
            'num_attention_heads': 16
        }
        result = analyzer.validate_config(bad_config)

        assert result['is_valid'] is False
        assert any('divisible' in e for e in result['errors'])

    def test_validate_config_warnings(self):
        analyzer = ConfigAnalyzer()
        config = {
            'hidden_size': 1024,
            'num_hidden_layers': 2,
            'num_attention_heads': 16,
            'vocab_size': 500,
            'max_position_embeddings': 256
        }
        result = analyzer.validate_config(config)

        assert len(result['warnings']) > 0

    def test_compare_configs_identical(self):
        analyzer = ConfigAnalyzer()
        result = analyzer.compare_configs(DIA_ENCODER_CONFIG, DIA_ENCODER_CONFIG)

        assert result['num_differences'] == 0
        assert result['similarity_percentage'] == 100.0

    def test_compare_configs_different(self):
        analyzer = ConfigAnalyzer()
        result = analyzer.compare_configs(DIA_ENCODER_CONFIG, DIA_DECODER_CONFIG)

        assert result['num_differences'] > 0
        assert result['similarity_percentage'] < 100.0
        assert 'hidden_size' in result['differences']

    def test_compare_configs_extra_keys(self):
        analyzer = ConfigAnalyzer()
        config_a = {'hidden_size': 1024, 'extra': 'value'}
        config_b = {'hidden_size': 1024}
        result = analyzer.compare_configs(config_a, config_b)

        assert 'extra' in result['keys_only_in_a']
        assert len(result['keys_only_in_b']) == 0

    def test_suggest_config_improvements(self):
        analyzer = ConfigAnalyzer()
        suggestions = analyzer.suggest_config_improvements(DIA_DECODER_CONFIG)

        assert isinstance(suggestions, list)
        # Decoder already uses GQA, so shouldn't suggest it
        assert not any(s['field'] == 'num_key_value_heads' for s in suggestions)

    def test_suggest_config_improvements_mha(self):
        analyzer = ConfigAnalyzer()
        mha_config = DIA_ENCODER_CONFIG.copy()
        suggestions = analyzer.suggest_config_improvements(mha_config)

        # Should suggest GQA since encoder uses MHA
        assert any(s['field'] == 'num_key_value_heads' for s in suggestions)

    def test_estimate_config_memory(self):
        analyzer = ConfigAnalyzer()
        result = analyzer.estimate_config_memory(DIA_DECODER_CONFIG)

        assert 'weights_bytes' in result
        assert 'weights_mb' in result
        assert 'weights_gb' in result
        assert 'activations_bytes' in result
        assert 'total_bytes' in result
        assert result['total_bytes'] > 0

    def test_get_config_summary(self):
        analyzer = ConfigAnalyzer()
        result = analyzer.get_config_summary(DIA_DECODER_CONFIG)

        assert 'validation' in result
        assert 'memory_estimate' in result
        assert 'suggested_improvements' in result
        assert 'key_metrics' in result


class TestDelayPatternAnalyzer:
    """Test DelayPatternAnalyzer class."""

    def test_analyze_pattern(self):
        analyzer = DelayPatternAnalyzer()
        result = analyzer.analyze_pattern(DIA_DELAY_PATTERN)

        assert result['min'] == 0
        assert result['max'] == 15
        assert result['num_channels'] == 9
        assert result['spread'] == 15
        assert result['is_sequential'] is False
        assert result['is_uniform'] is False

    def test_analyze_pattern_empty(self):
        analyzer = DelayPatternAnalyzer()
        result = analyzer.analyze_pattern([])

        assert result['min'] == 0
        assert result['max'] == 0
        assert result['mean'] == 0.0
        assert result['is_sequential'] is False

    def test_analyze_pattern_sequential(self):
        analyzer = DelayPatternAnalyzer()
        result = analyzer.analyze_pattern([0, 1, 2, 3, 4])

        assert result['is_sequential'] is True
        assert result['is_uniform'] is False

    def test_analyze_pattern_uniform(self):
        analyzer = DelayPatternAnalyzer()
        result = analyzer.analyze_pattern([5, 5, 5, 5])

        assert result['is_sequential'] is False
        assert result['is_uniform'] is True

    def test_estimate_delay_overhead(self):
        analyzer = DelayPatternAnalyzer()
        result = analyzer.estimate_delay_overhead(DIA_DELAY_PATTERN, 1000)

        assert 'wasted_tokens' in result
        assert 'overhead_ratio' in result
        assert 'overhead_percentage' in result
        assert result['max_delay'] == 15
        assert result['wasted_tokens'] == 15 * 9

    def test_estimate_delay_overhead_empty(self):
        analyzer = DelayPatternAnalyzer()
        result = analyzer.estimate_delay_overhead([], 1000)

        assert result['wasted_tokens'] == 0
        assert result['overhead_ratio'] == 0.0
        assert result['effective_length'] == 1000

    def test_compare_patterns(self):
        analyzer = DelayPatternAnalyzer()
        pattern_a = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        pattern_b = DIA_DELAY_PATTERN
        result = analyzer.compare_patterns(pattern_a, pattern_b)

        assert 'pattern_a_stats' in result
        assert 'pattern_b_stats' in result
        assert 'spread_difference' in result
        assert 'overhead_difference' in result

    def test_suggest_alternative_patterns(self):
        analyzer = DelayPatternAnalyzer()
        suggestions = analyzer.suggest_alternative_patterns(DIA_DELAY_PATTERN, 9)

        assert len(suggestions) >= 3
        assert any(s['name'] == 'sequential' for s in suggestions)
        assert any(s['name'] == 'uniform' for s in suggestions)
        assert any(s['name'] == 'logarithmic' for s in suggestions)

        # Check recommendations
        for suggestion in suggestions:
            assert 'recommended' in suggestion
            assert 'overhead_vs_current' in suggestion

    def test_suggest_alternative_patterns_single_channel(self):
        analyzer = DelayPatternAnalyzer()
        suggestions = analyzer.suggest_alternative_patterns([0], 1)

        assert len(suggestions) >= 2

    def test_calculate_effective_length(self):
        analyzer = DelayPatternAnalyzer()
        result = analyzer.calculate_effective_length(DIA_DELAY_PATTERN, 1000)

        assert result['total_length'] == 1000
        assert result['max_delay'] == 15
        assert result['effective_length'] == 985
        assert result['num_channels'] == 9

    def test_calculate_effective_length_empty(self):
        analyzer = DelayPatternAnalyzer()
        result = analyzer.calculate_effective_length([], 1000)

        assert result['max_delay'] == 0
        assert result['effective_length'] == 1000


class TestGenerationProfiler:
    """Test GenerationProfiler class."""

    def test_profile_generation_params(self):
        profiler = GenerationProfiler()
        result = profiler.profile_generation_params(50, 1000, 9, 1)

        assert result['text_length'] == 50
        assert result['max_tokens'] == 1000
        assert result['num_channels'] == 9
        assert result['batch_size'] == 1
        assert result['total_tokens_generated'] == 9000
        assert result['estimated_flops'] > 0
        assert result['estimated_memory_mb'] > 0

    def test_profile_generation_params_batch(self):
        profiler = GenerationProfiler()
        result = profiler.profile_generation_params(100, 500, 9, 4)

        assert result['batch_size'] == 4
        assert result['total_tokens_generated'] == 500 * 9 * 4

    def test_estimate_generation_time(self):
        profiler = GenerationProfiler()
        result = profiler.estimate_generation_time(1000, 50)

        assert result['num_tokens'] == 1000
        assert result['tokens_per_second'] == 50
        assert result['generation_time_seconds'] == 20.0
        assert 'audio_duration_seconds' in result
        assert 'realtime_factor' in result
        assert 'is_realtime' in result

    def test_estimate_generation_time_zero_tps(self):
        profiler = GenerationProfiler()
        result = profiler.estimate_generation_time(1000, 0)

        # Should handle zero gracefully
        assert result['generation_time_seconds'] > 0

    def test_analyze_sampling_config_quality_focused(self):
        profiler = GenerationProfiler()
        result = profiler.analyze_sampling_config(0.6, 0.8, 10, 2.0)

        assert result['temperature'] == 0.6
        assert result['top_p'] == 0.8
        assert result['top_k'] == 10
        assert result['cfg_scale'] == 2.0
        assert result['balance'] == 'quality-focused'

    def test_analyze_sampling_config_diversity_focused(self):
        profiler = GenerationProfiler()
        result = profiler.analyze_sampling_config(1.5, 0.95, 150, 1.0)

        assert result['balance'] in ['diversity-focused', 'balanced']

    def test_analyze_sampling_config_recommendations(self):
        profiler = GenerationProfiler()
        result = profiler.analyze_sampling_config(2.0, 0.5, 50, 0.5)

        assert 'recommendations' in result
        assert len(result['recommendations']) > 0

    def test_estimate_audio_duration(self):
        profiler = GenerationProfiler()
        result = profiler.estimate_audio_duration(1000, 44100, 512)

        assert result['num_tokens'] == 1000
        assert result['sample_rate'] == 44100
        assert result['ratio'] == 512
        assert result['num_samples'] == 512000
        assert result['duration_seconds'] > 0
        assert 'duration_formatted' in result

    def test_estimate_audio_duration_defaults(self):
        profiler = GenerationProfiler()
        result = profiler.estimate_audio_duration(500)

        assert result['sample_rate'] == 44100
        assert result['ratio'] == 512

    def test_get_generation_summary(self):
        profiler = GenerationProfiler()
        result = profiler.get_generation_summary(
            "Hello world, this is a test.",
            1000,
            1.0,
            0.9,
            1.5
        )

        assert 'input' in result
        assert 'compute_profile' in result
        assert 'timing_estimate' in result
        assert 'sampling_analysis' in result
        assert 'audio_duration' in result
        assert 'overall_quality' in result

    def test_get_generation_summary_long_text(self):
        profiler = GenerationProfiler()
        long_text = "A" * 200
        result = profiler.get_generation_summary(long_text, 500, 0.8, 0.9, 1.2)

        # Text should be truncated in output
        assert len(result['input']['text']) <= 103  # 100 + '...'
        assert result['input']['text_length'] == 200

    def test_classify_speed(self):
        profiler = GenerationProfiler()

        assert 'very fast' in profiler._classify_speed(2.5)
        assert 'realtime' in profiler._classify_speed(1.2)
        assert 'slow' in profiler._classify_speed(0.7)
        assert 'very slow' in profiler._classify_speed(0.3)

    def test_format_duration(self):
        profiler = GenerationProfiler()

        assert profiler._format_duration(65) == "01:05"
        assert profiler._format_duration(125) == "02:05"
        assert profiler._format_duration(30) == "00:30"

    def test_get_sampling_recommendations_balanced(self):
        profiler = GenerationProfiler()
        result = profiler.analyze_sampling_config(1.0, 0.9, 50, 1.5)

        assert any('well-balanced' in r.lower() for r in result['recommendations'])

    def test_assess_overall_quality_excellent(self):
        profiler = GenerationProfiler()
        sampling = {'quality_score': 75}
        timing = {'is_realtime': True}

        quality = profiler._assess_overall_quality(sampling, timing)
        assert quality == 'excellent'

    def test_assess_overall_quality_needs_improvement(self):
        profiler = GenerationProfiler()
        sampling = {'quality_score': 30}
        timing = {'is_realtime': False}

        quality = profiler._assess_overall_quality(sampling, timing)
        assert quality == 'needs improvement'


class TestIntegration:
    """Integration tests using multiple analyzers."""

    def test_full_dia_analysis(self):
        """Test complete analysis of Dia architecture."""
        arch_analyzer = ArchitectureAnalyzer()
        attn_analyzer = AttentionAnalyzer()
        config_analyzer = ConfigAnalyzer()

        # Architecture analysis
        arch_summary = arch_analyzer.get_architecture_summary(
            DIA_ENCODER_CONFIG,
            DIA_DECODER_CONFIG
        )
        assert arch_summary['efficiency_score'] > 0

        # Attention analysis
        attn_summary = attn_analyzer.get_attention_summary(
            DIA_ENCODER_CONFIG,
            DIA_DECODER_CONFIG
        )
        assert attn_summary['decoder_gqa_analysis']['is_gqa']

        # Config validation
        encoder_validation = config_analyzer.validate_config(DIA_ENCODER_CONFIG)
        decoder_validation = config_analyzer.validate_config(DIA_DECODER_CONFIG)
        assert encoder_validation['is_valid']
        assert decoder_validation['is_valid']

    def test_generation_with_delay_analysis(self):
        """Test generation profiling with delay pattern analysis."""
        delay_analyzer = DelayPatternAnalyzer()
        gen_profiler = GenerationProfiler()

        # Analyze delay pattern
        delay_stats = delay_analyzer.analyze_pattern(DIA_DELAY_PATTERN)
        assert delay_stats['num_channels'] == 9

        # Profile generation
        gen_profile = gen_profiler.profile_generation_params(
            100,
            1000,
            delay_stats['num_channels'],
            1
        )
        assert gen_profile['num_channels'] == 9

        # Calculate overhead
        overhead = delay_analyzer.estimate_delay_overhead(DIA_DELAY_PATTERN, 1000)
        assert overhead['max_delay'] == delay_stats['max']
