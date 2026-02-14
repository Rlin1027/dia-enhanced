"""
Analysis tools for Dia TTS architecture and generation.

Provides pure-Python analyzers for:
- Architecture: model structure, parameter counts, memory estimates
- Attention: GQA, KV cache, attention patterns
- Config: validation, comparison, optimization suggestions
- Delay patterns: audio delay overhead analysis
- Generation: profiling generation params and performance
"""

from typing import Dict, List, Any, Tuple


class ArchitectureAnalyzer:
    """Analyze model architecture from config dicts."""

    def analyze_model(self, encoder_config: Dict[str, Any], decoder_config: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze full model architecture."""
        encoder_params = self.estimate_parameters(encoder_config)
        decoder_params = self.estimate_parameters(decoder_config)
        total_params = encoder_params + decoder_params

        encoder_memory = self._estimate_config_memory(encoder_config)
        decoder_memory = self._estimate_config_memory(decoder_config)

        return {
            'total_parameters': total_params,
            'encoder_parameters': encoder_params,
            'decoder_parameters': decoder_params,
            'encoder_layers': encoder_config.get('num_hidden_layers', 0),
            'decoder_layers': decoder_config.get('num_hidden_layers', 0),
            'encoder_hidden_size': encoder_config.get('hidden_size', 0),
            'decoder_hidden_size': decoder_config.get('hidden_size', 0),
            'total_memory_mb': (encoder_memory + decoder_memory) / (1024 * 1024),
            'encoder_memory_mb': encoder_memory / (1024 * 1024),
            'decoder_memory_mb': decoder_memory / (1024 * 1024)
        }

    def compare_encoder_decoder(self, encoder_config: Dict[str, Any], decoder_config: Dict[str, Any]) -> Dict[str, Any]:
        """Compare encoder and decoder configurations."""
        encoder_params = self.estimate_parameters(encoder_config)
        decoder_params = self.estimate_parameters(decoder_config)

        encoder_hidden = encoder_config.get('hidden_size', 1)
        decoder_hidden = decoder_config.get('hidden_size', 1)

        encoder_layers = encoder_config.get('num_hidden_layers', 0)
        decoder_layers = decoder_config.get('num_hidden_layers', 0)

        return {
            'parameter_ratio': decoder_params / max(encoder_params, 1),
            'hidden_size_ratio': decoder_hidden / max(encoder_hidden, 1),
            'layer_ratio': decoder_layers / max(encoder_layers, 1),
            'encoder_params': encoder_params,
            'decoder_params': decoder_params,
            'total_params': encoder_params + decoder_params,
            'decoder_percentage': (decoder_params / max(encoder_params + decoder_params, 1)) * 100
        }

    def estimate_parameters(self, config: Dict[str, Any]) -> int:
        """Estimate total parameter count from config."""
        hidden_size = config.get('hidden_size', 0)
        num_layers = config.get('num_hidden_layers', 0)
        num_heads = config.get('num_attention_heads', 0)
        vocab_size = config.get('vocab_size', 0)
        max_position_embeddings = config.get('max_position_embeddings', 0)
        intermediate_size = config.get('intermediate_size', hidden_size * 4)

        # Embeddings
        token_embeddings = vocab_size * hidden_size if vocab_size > 0 else 0
        position_embeddings = max_position_embeddings * hidden_size if max_position_embeddings > 0 else 0

        # Per-layer parameters
        # Self-attention: Q, K, V, O projections
        attention_params = 4 * hidden_size * hidden_size

        # FFN: two linear layers
        ffn_params = hidden_size * intermediate_size + intermediate_size * hidden_size

        # Layer norms (2 per layer: pre-attn, pre-ffn)
        norm_params = 2 * hidden_size * 2  # scale and bias

        layer_params = (attention_params + ffn_params + norm_params) * num_layers

        # Final layer norm
        final_norm = hidden_size * 2

        # LM head (if vocab_size exists, likely a decoder)
        lm_head = vocab_size * hidden_size if vocab_size > 0 else 0

        total = token_embeddings + position_embeddings + layer_params + final_norm + lm_head

        return total

    def get_architecture_summary(self, encoder_config: Dict[str, Any], decoder_config: Dict[str, Any]) -> Dict[str, Any]:
        """Get comprehensive architecture summary."""
        analysis = self.analyze_model(encoder_config, decoder_config)
        comparison = self.compare_encoder_decoder(encoder_config, decoder_config)
        bottlenecks = self.identify_bottlenecks(encoder_config, decoder_config)

        return {
            'analysis': analysis,
            'comparison': comparison,
            'bottlenecks': bottlenecks,
            'efficiency_score': self._calculate_efficiency_score(encoder_config, decoder_config)
        }

    def identify_bottlenecks(self, encoder_config: Dict[str, Any], decoder_config: Dict[str, Any]) -> List[str]:
        """Identify potential architectural bottlenecks."""
        bottlenecks = []

        encoder_hidden = encoder_config.get('hidden_size', 0)
        decoder_hidden = decoder_config.get('hidden_size', 0)
        encoder_layers = encoder_config.get('num_hidden_layers', 0)
        decoder_layers = decoder_config.get('num_hidden_layers', 0)

        # Hidden size mismatch
        if encoder_hidden != decoder_hidden:
            bottlenecks.append(f"Hidden size mismatch: encoder {encoder_hidden} vs decoder {decoder_hidden}")

        # Decoder much larger than encoder
        decoder_params = self.estimate_parameters(decoder_config)
        encoder_params = self.estimate_parameters(encoder_config)
        if decoder_params > encoder_params * 3:
            bottlenecks.append(f"Decoder {decoder_params/encoder_params:.1f}x larger than encoder - potential inference bottleneck")

        # Small encoder
        if encoder_layers < 6:
            bottlenecks.append(f"Shallow encoder ({encoder_layers} layers) may limit text representation quality")

        # GQA configuration
        decoder_num_heads = decoder_config.get('num_attention_heads', 0)
        decoder_num_kv_heads = decoder_config.get('num_key_value_heads', decoder_num_heads)
        if decoder_num_kv_heads < decoder_num_heads:
            group_size = decoder_num_heads // decoder_num_kv_heads
            if group_size > 8:
                bottlenecks.append(f"Large GQA group size ({group_size}) may impact quality")

        # Max positions
        decoder_max_pos = decoder_config.get('max_position_embeddings', 0)
        if decoder_max_pos < 2048:
            bottlenecks.append(f"Limited decoder context ({decoder_max_pos} tokens) may restrict long-form generation")

        return bottlenecks

    def _estimate_config_memory(self, config: Dict[str, Any]) -> int:
        """Estimate memory usage in bytes (FP32)."""
        params = self.estimate_parameters(config)
        return params * 4  # 4 bytes per FP32 parameter

    def _calculate_efficiency_score(self, encoder_config: Dict[str, Any], decoder_config: Dict[str, Any]) -> float:
        """Calculate efficiency score (0-100) based on architecture balance."""
        encoder_params = self.estimate_parameters(encoder_config)
        decoder_params = self.estimate_parameters(decoder_config)

        # Ideal ratio: decoder 1.5-2.5x encoder
        ratio = decoder_params / max(encoder_params, 1)
        ratio_score = 100 if 1.5 <= ratio <= 2.5 else max(0, 100 - abs(ratio - 2.0) * 20)

        # Layer depth balance
        encoder_layers = encoder_config.get('num_hidden_layers', 0)
        decoder_layers = decoder_config.get('num_hidden_layers', 0)
        layer_ratio = decoder_layers / max(encoder_layers, 1)
        layer_score = 100 if 1.2 <= layer_ratio <= 2.0 else max(0, 100 - abs(layer_ratio - 1.5) * 30)

        return (ratio_score + layer_score) / 2


class AttentionAnalyzer:
    """Analyze attention patterns and configurations."""

    def analyze_attention_config(self, num_heads: int, num_kv_heads: int, head_dim: int, hidden_size: int) -> Dict[str, Any]:
        """Analyze attention configuration."""
        group_size = num_heads // max(num_kv_heads, 1) if num_kv_heads > 0 else num_heads
        is_gqa = num_kv_heads < num_heads and num_kv_heads > 0
        is_mha = num_heads == num_kv_heads
        is_mqa = num_kv_heads == 1

        # Memory per head (K and V cache for one token)
        memory_per_kv_head = head_dim * 2 * 4  # 2 for K+V, 4 bytes for FP32
        total_kv_memory = memory_per_kv_head * num_kv_heads

        return {
            'num_heads': num_heads,
            'num_kv_heads': num_kv_heads,
            'head_dim': head_dim,
            'hidden_size': hidden_size,
            'group_size': group_size,
            'is_gqa': is_gqa,
            'is_mha': is_mha,
            'is_mqa': is_mqa,
            'memory_per_token_bytes': total_kv_memory,
            'memory_savings_ratio': num_heads / max(num_kv_heads, 1)
        }

    def compare_self_cross_attention(self, decoder_config: Dict[str, Any]) -> Dict[str, Any]:
        """Compare self-attention vs cross-attention in decoder."""
        num_heads = decoder_config.get('num_attention_heads', 0)
        num_kv_heads = decoder_config.get('num_key_value_heads', num_heads)
        hidden_size = decoder_config.get('hidden_size', 0)
        head_dim = hidden_size // num_heads if num_heads > 0 else 0

        # Self-attention uses GQA
        self_attn = self.analyze_attention_config(num_heads, num_kv_heads, head_dim, hidden_size)

        # Cross-attention typically uses full MHA (no KV reduction)
        cross_attn = self.analyze_attention_config(num_heads, num_heads, head_dim, hidden_size)

        return {
            'self_attention': self_attn,
            'cross_attention': cross_attn,
            'memory_ratio': cross_attn['memory_per_token_bytes'] / max(self_attn['memory_per_token_bytes'], 1),
            'self_uses_gqa': self_attn['is_gqa'],
            'cross_uses_gqa': False,  # Cross-attention typically doesn't use GQA
            'total_memory_per_token': self_attn['memory_per_token_bytes'] + cross_attn['memory_per_token_bytes']
        }

    def estimate_attention_memory(self, seq_len: int, batch_size: int, num_heads: int, head_dim: int, num_layers: int) -> Dict[str, Any]:
        """Estimate KV cache memory usage."""
        # K and V for each token, each layer
        bytes_per_token_per_layer = num_heads * head_dim * 2 * 4  # 2 for K+V, 4 bytes FP32
        total_bytes = bytes_per_token_per_layer * seq_len * batch_size * num_layers

        return {
            'total_bytes': total_bytes,
            'total_mb': total_bytes / (1024 * 1024),
            'total_gb': total_bytes / (1024 * 1024 * 1024),
            'per_layer_mb': (bytes_per_token_per_layer * seq_len * batch_size) / (1024 * 1024),
            'per_token_bytes': bytes_per_token_per_layer * num_layers,
            'batch_size': batch_size,
            'seq_len': seq_len,
            'num_layers': num_layers
        }

    def analyze_gqa_efficiency(self, num_heads: int, num_kv_heads: int) -> Dict[str, Any]:
        """Analyze GQA (Grouped Query Attention) efficiency."""
        group_size = num_heads // max(num_kv_heads, 1) if num_kv_heads > 0 else num_heads
        memory_savings = num_heads / max(num_kv_heads, 1) if num_kv_heads > 0 else 1.0

        # Estimate compute savings (KV projections are smaller)
        compute_savings_ratio = 1.0 - (num_kv_heads / max(num_heads, 1)) if num_heads > 0 else 0.0

        return {
            'group_size': group_size,
            'memory_savings_ratio': memory_savings,
            'compute_savings_ratio': compute_savings_ratio,
            'num_heads': num_heads,
            'num_kv_heads': num_kv_heads,
            'is_gqa': num_kv_heads < num_heads and num_kv_heads > 1,
            'is_mqa': num_kv_heads == 1,
            'is_mha': num_heads == num_kv_heads,
            'quality_tradeoff': 'low' if group_size <= 4 else 'medium' if group_size <= 8 else 'high'
        }

    def get_attention_summary(self, encoder_config: Dict[str, Any], decoder_config: Dict[str, Any]) -> Dict[str, Any]:
        """Comprehensive attention summary for both encoder and decoder."""
        # Encoder attention
        enc_heads = encoder_config.get('num_attention_heads', 0)
        enc_hidden = encoder_config.get('hidden_size', 0)
        enc_head_dim = enc_hidden // enc_heads if enc_heads > 0 else 0
        enc_kv_heads = encoder_config.get('num_key_value_heads', enc_heads)

        encoder_attn = self.analyze_attention_config(enc_heads, enc_kv_heads, enc_head_dim, enc_hidden)

        # Decoder attention
        dec_heads = decoder_config.get('num_attention_heads', 0)
        dec_hidden = decoder_config.get('hidden_size', 0)
        dec_head_dim = dec_hidden // dec_heads if dec_heads > 0 else 0
        dec_kv_heads = decoder_config.get('num_key_value_heads', dec_heads)

        decoder_self_cross = self.compare_self_cross_attention(decoder_config)
        decoder_gqa = self.analyze_gqa_efficiency(dec_heads, dec_kv_heads)

        return {
            'encoder_attention': encoder_attn,
            'decoder_attention': decoder_self_cross,
            'decoder_gqa_analysis': decoder_gqa,
            'memory_efficiency_score': self._calculate_memory_efficiency(encoder_attn, decoder_self_cross)
        }

    def _calculate_memory_efficiency(self, encoder_attn: Dict[str, Any], decoder_attn: Dict[str, Any]) -> float:
        """Calculate memory efficiency score (0-100)."""
        # Higher savings ratio = better efficiency
        encoder_savings = encoder_attn.get('memory_savings_ratio', 1.0)
        decoder_self_savings = decoder_attn['self_attention'].get('memory_savings_ratio', 1.0)

        # Normalize: MHA (1.0) = 50, GQA-4 (4.0) = 100
        encoder_score = min(100, (encoder_savings - 1.0) / 3.0 * 50 + 50)
        decoder_score = min(100, (decoder_self_savings - 1.0) / 3.0 * 50 + 50)

        return (encoder_score + decoder_score) / 2


class ConfigAnalyzer:
    """Analyze and validate model configurations."""

    def validate_config(self, config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Validate configuration and return warnings/errors."""
        warnings = []
        errors = []

        # Required fields
        required_fields = ['hidden_size', 'num_hidden_layers', 'num_attention_heads']
        for field in required_fields:
            if field not in config_dict or config_dict[field] <= 0:
                errors.append(f"Missing or invalid required field: {field}")

        # Validate attention heads
        hidden_size = config_dict.get('hidden_size', 0)
        num_heads = config_dict.get('num_attention_heads', 0)
        if hidden_size > 0 and num_heads > 0:
            if hidden_size % num_heads != 0:
                errors.append(f"hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_heads})")

        # Validate GQA configuration
        num_kv_heads = config_dict.get('num_key_value_heads', num_heads)
        if num_heads > 0 and num_kv_heads > 0:
            if num_heads % num_kv_heads != 0:
                warnings.append(f"num_attention_heads ({num_heads}) should be divisible by num_key_value_heads ({num_kv_heads})")

        # Validate vocab size
        vocab_size = config_dict.get('vocab_size', 0)
        if vocab_size > 0 and vocab_size < 1000:
            warnings.append(f"Unusually small vocab_size: {vocab_size}")

        # Validate layer count
        num_layers = config_dict.get('num_hidden_layers', 0)
        if num_layers < 4:
            warnings.append(f"Very shallow model: {num_layers} layers")
        elif num_layers > 48:
            warnings.append(f"Very deep model: {num_layers} layers - may be slow")

        # Validate max positions
        max_pos = config_dict.get('max_position_embeddings', 0)
        if max_pos < 512:
            warnings.append(f"Limited context window: {max_pos} tokens")

        return {
            'is_valid': len(errors) == 0,
            'warnings': warnings,
            'errors': errors,
            'num_warnings': len(warnings),
            'num_errors': len(errors)
        }

    def compare_configs(self, config_a: Dict[str, Any], config_b: Dict[str, Any]) -> Dict[str, Any]:
        """Compare two configurations and highlight differences."""
        differences = {}
        all_keys = set(config_a.keys()) | set(config_b.keys())

        for key in all_keys:
            val_a = config_a.get(key)
            val_b = config_b.get(key)

            if val_a != val_b:
                differences[key] = {
                    'config_a': val_a,
                    'config_b': val_b,
                    'changed': True
                }

        # Calculate similarity score
        matching_keys = sum(1 for k in all_keys if config_a.get(k) == config_b.get(k))
        similarity = (matching_keys / len(all_keys) * 100) if all_keys else 100.0

        return {
            'differences': differences,
            'num_differences': len(differences),
            'similarity_percentage': similarity,
            'keys_only_in_a': [k for k in config_a if k not in config_b],
            'keys_only_in_b': [k for k in config_b if k not in config_a]
        }

    def suggest_config_improvements(self, config_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Suggest configuration improvements."""
        suggestions = []

        hidden_size = config_dict.get('hidden_size', 0)
        num_heads = config_dict.get('num_attention_heads', 0)
        num_kv_heads = config_dict.get('num_key_value_heads', num_heads)
        num_layers = config_dict.get('num_hidden_layers', 0)
        intermediate_size = config_dict.get('intermediate_size', hidden_size * 4)

        # GQA suggestion
        if num_heads == num_kv_heads and num_heads > 4:
            suggested_kv = max(1, num_heads // 4)
            suggestions.append({
                'field': 'num_key_value_heads',
                'current': num_kv_heads,
                'suggested': suggested_kv,
                'reason': f'Enable GQA for {num_heads//suggested_kv}x memory savings with minimal quality loss',
                'impact': 'memory'
            })

        # FFN size suggestion
        if intermediate_size == hidden_size * 4:
            suggestions.append({
                'field': 'intermediate_size',
                'current': intermediate_size,
                'suggested': int(hidden_size * 3.5),
                'reason': 'Reduce FFN size slightly for better efficiency',
                'impact': 'compute'
            })

        # Layer count suggestion
        if num_layers > 24:
            suggestions.append({
                'field': 'num_hidden_layers',
                'current': num_layers,
                'suggested': 24,
                'reason': 'Reduce layer count for faster inference with minimal quality impact',
                'impact': 'speed'
            })

        # Hidden size alignment
        if hidden_size % 128 != 0:
            aligned = ((hidden_size + 127) // 128) * 128
            suggestions.append({
                'field': 'hidden_size',
                'current': hidden_size,
                'suggested': aligned,
                'reason': 'Align hidden size to 128 for better hardware utilization',
                'impact': 'hardware'
            })

        return suggestions

    def estimate_config_memory(self, config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Estimate memory usage from configuration."""
        arch_analyzer = ArchitectureAnalyzer()
        params = arch_analyzer.estimate_parameters(config_dict)

        # Model weights (FP32)
        weights_bytes = params * 4

        # Activations (approximate, batch_size=1, seq_len=1024)
        hidden_size = config_dict.get('hidden_size', 0)
        num_layers = config_dict.get('num_hidden_layers', 0)
        seq_len = min(config_dict.get('max_position_embeddings', 1024), 1024)

        # Per-layer activations: hidden states + attention scores
        activations_per_layer = hidden_size * seq_len * 4  # FP32
        activations_bytes = activations_per_layer * num_layers

        total_bytes = weights_bytes + activations_bytes

        return {
            'weights_bytes': weights_bytes,
            'weights_mb': weights_bytes / (1024 * 1024),
            'weights_gb': weights_bytes / (1024 * 1024 * 1024),
            'activations_bytes': activations_bytes,
            'activations_mb': activations_bytes / (1024 * 1024),
            'total_bytes': total_bytes,
            'total_mb': total_bytes / (1024 * 1024),
            'total_gb': total_bytes / (1024 * 1024 * 1024),
            'assumed_seq_len': seq_len
        }

    def get_config_summary(self, config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Get human-readable configuration summary."""
        validation = self.validate_config(config_dict)
        memory = self.estimate_config_memory(config_dict)
        improvements = self.suggest_config_improvements(config_dict)

        return {
            'validation': validation,
            'memory_estimate': memory,
            'suggested_improvements': improvements,
            'key_metrics': {
                'hidden_size': config_dict.get('hidden_size', 0),
                'num_layers': config_dict.get('num_hidden_layers', 0),
                'num_heads': config_dict.get('num_attention_heads', 0),
                'vocab_size': config_dict.get('vocab_size', 0),
                'max_positions': config_dict.get('max_position_embeddings', 0)
            }
        }


class DelayPatternAnalyzer:
    """Analyze audio delay patterns for multi-channel generation."""

    def analyze_pattern(self, delay_pattern: List[int]) -> Dict[str, Any]:
        """Analyze delay pattern statistics."""
        if not delay_pattern:
            return {
                'min': 0,
                'max': 0,
                'mean': 0.0,
                'spread': 0,
                'unique_values': 0,
                'total_delay': 0,
                'is_sequential': False,
                'is_uniform': False
            }

        min_delay = min(delay_pattern)
        max_delay = max(delay_pattern)
        mean_delay = sum(delay_pattern) / len(delay_pattern)
        spread = max_delay - min_delay
        unique_values = len(set(delay_pattern))
        total_delay = sum(delay_pattern)

        # Check if sequential (each element = index)
        is_sequential = all(delay_pattern[i] == i for i in range(len(delay_pattern)))

        # Check if uniform (all same value)
        is_uniform = len(set(delay_pattern)) == 1

        return {
            'min': min_delay,
            'max': max_delay,
            'mean': mean_delay,
            'spread': spread,
            'unique_values': unique_values,
            'total_delay': total_delay,
            'num_channels': len(delay_pattern),
            'is_sequential': is_sequential,
            'is_uniform': is_uniform
        }

    def estimate_delay_overhead(self, delay_pattern: List[int], seq_len: int) -> Dict[str, Any]:
        """Estimate delay overhead in generation."""
        if not delay_pattern:
            return {
                'wasted_tokens': 0,
                'overhead_ratio': 0.0,
                'effective_length': seq_len,
                'total_generated': seq_len
            }

        max_delay = max(delay_pattern)
        num_channels = len(delay_pattern)

        # Wasted tokens = padding required for delay pattern
        wasted_tokens = max_delay * num_channels

        # Total tokens generated including delays
        total_generated = seq_len * num_channels + wasted_tokens

        # Overhead ratio
        overhead_ratio = wasted_tokens / max(total_generated, 1)

        # Effective audio length (after removing delay overhead)
        effective_length = seq_len - max_delay

        return {
            'wasted_tokens': wasted_tokens,
            'overhead_ratio': overhead_ratio,
            'overhead_percentage': overhead_ratio * 100,
            'effective_length': max(0, effective_length),
            'total_generated': total_generated,
            'max_delay': max_delay,
            'num_channels': num_channels
        }

    def compare_patterns(self, pattern_a: List[int], pattern_b: List[int]) -> Dict[str, Any]:
        """Compare two delay patterns."""
        stats_a = self.analyze_pattern(pattern_a)
        stats_b = self.analyze_pattern(pattern_b)

        # Overhead comparison (assume 1000 token sequence)
        overhead_a = self.estimate_delay_overhead(pattern_a, 1000)
        overhead_b = self.estimate_delay_overhead(pattern_b, 1000)

        return {
            'pattern_a_stats': stats_a,
            'pattern_b_stats': stats_b,
            'spread_difference': stats_b['spread'] - stats_a['spread'],
            'overhead_difference': overhead_b['overhead_percentage'] - overhead_a['overhead_percentage'],
            'pattern_a_better': overhead_a['overhead_ratio'] < overhead_b['overhead_ratio'],
            'efficiency_gain': (overhead_b['overhead_ratio'] - overhead_a['overhead_ratio']) * 100
        }

    def suggest_alternative_patterns(self, delay_pattern: List[int], num_channels: int) -> List[Dict[str, Any]]:
        """Suggest alternative delay patterns."""
        suggestions = []

        # Sequential pattern (0, 1, 2, 3, ...)
        sequential = list(range(num_channels))
        suggestions.append({
            'name': 'sequential',
            'pattern': sequential,
            'description': 'Minimal sequential delays (0, 1, 2, ...)',
            'max_delay': num_channels - 1,
            'total_delay': sum(sequential)
        })

        # Uniform pattern (all zeros)
        uniform = [0] * num_channels
        suggestions.append({
            'name': 'uniform',
            'pattern': uniform,
            'description': 'No delays, all channels start together',
            'max_delay': 0,
            'total_delay': 0
        })

        # Logarithmic spacing
        if num_channels > 1:
            import math
            log_pattern = [int(math.log2(i + 1)) for i in range(num_channels)]
            suggestions.append({
                'name': 'logarithmic',
                'pattern': log_pattern,
                'description': 'Logarithmic spacing for gradual onset',
                'max_delay': max(log_pattern),
                'total_delay': sum(log_pattern)
            })

        # Current pattern analysis
        current_stats = self.analyze_pattern(delay_pattern)
        current_overhead = self.estimate_delay_overhead(delay_pattern, 1000)

        # Add current pattern info to each suggestion
        for suggestion in suggestions:
            alt_overhead = self.estimate_delay_overhead(suggestion['pattern'], 1000)
            suggestion['overhead_vs_current'] = alt_overhead['overhead_percentage'] - current_overhead['overhead_percentage']
            suggestion['recommended'] = alt_overhead['overhead_ratio'] < current_overhead['overhead_ratio']

        return suggestions

    def calculate_effective_length(self, delay_pattern: List[int], total_length: int) -> Dict[str, Any]:
        """Calculate effective audio length after accounting for delays."""
        max_delay = max(delay_pattern) if delay_pattern else 0
        effective_length = total_length - max_delay

        return {
            'total_length': total_length,
            'max_delay': max_delay,
            'effective_length': max(0, effective_length),
            'reduction_percentage': (max_delay / max(total_length, 1)) * 100,
            'num_channels': len(delay_pattern)
        }


class GenerationProfiler:
    """Profile generation parameters and performance."""

    def profile_generation_params(self, text_len: int, max_tokens: int, num_channels: int, batch_size: int) -> Dict[str, Any]:
        """Profile generation parameters and estimate compute."""
        # Estimate total tokens to generate
        total_tokens = max_tokens * num_channels * batch_size

        # Estimate FLOPs (very rough approximation)
        # Decoder forward pass: ~6 * params per token (2 for matmul, 4 for FFN)
        # Assume ~1.6B param decoder
        decoder_params = 1.6e9
        flops_per_token = 6 * decoder_params
        total_flops = flops_per_token * total_tokens

        # Memory estimate (KV cache + activations)
        # Assume 2048 hidden, 18 layers, 16 heads, 4 KV heads
        bytes_per_token = (2048 * 2 * 4 * 18) * 4  # hidden * K+V * kv_heads * layers * fp32
        total_memory_bytes = bytes_per_token * max_tokens * batch_size

        return {
            'text_length': text_len,
            'max_tokens': max_tokens,
            'num_channels': num_channels,
            'batch_size': batch_size,
            'total_tokens_generated': total_tokens,
            'estimated_flops': total_flops,
            'estimated_memory_mb': total_memory_bytes / (1024 * 1024),
            'estimated_memory_gb': total_memory_bytes / (1024 * 1024 * 1024),
            'tokens_per_second_needed': total_tokens / 10  # Assume 10s target
        }

    def estimate_generation_time(self, num_tokens: int, tokens_per_second: float) -> Dict[str, Any]:
        """Estimate generation time and audio duration."""
        generation_time = num_tokens / max(tokens_per_second, 0.01)

        # Assume 44100 Hz sample rate, 512 ratio
        audio_duration = num_tokens * 512 / 44100

        realtime_factor = audio_duration / max(generation_time, 0.01)

        return {
            'num_tokens': num_tokens,
            'tokens_per_second': tokens_per_second,
            'generation_time_seconds': generation_time,
            'audio_duration_seconds': audio_duration,
            'realtime_factor': realtime_factor,
            'is_realtime': realtime_factor >= 1.0,
            'speed_description': self._classify_speed(realtime_factor)
        }

    def analyze_sampling_config(self, temperature: float, top_p: float, top_k: int, cfg_scale: float) -> Dict[str, Any]:
        """Analyze sampling configuration for quality/diversity tradeoff."""
        # Quality indicators
        quality_score = 50.0
        diversity_score = 50.0

        # Temperature impact
        if temperature < 0.7:
            quality_score += 20
            diversity_score -= 20
        elif temperature > 1.3:
            quality_score -= 20
            diversity_score += 20

        # Top-p impact
        if top_p < 0.8:
            quality_score += 10
            diversity_score -= 10
        elif top_p > 0.95:
            diversity_score += 10

        # Top-k impact
        if top_k > 0 and top_k < 20:
            quality_score += 10
            diversity_score -= 15
        elif top_k > 100:
            diversity_score += 10

        # CFG scale impact
        if cfg_scale > 1.5:
            quality_score += 15
        elif cfg_scale < 0.5:
            quality_score -= 15

        quality_score = max(0, min(100, quality_score))
        diversity_score = max(0, min(100, diversity_score))

        return {
            'temperature': temperature,
            'top_p': top_p,
            'top_k': top_k,
            'cfg_scale': cfg_scale,
            'quality_score': quality_score,
            'diversity_score': diversity_score,
            'balance': 'quality-focused' if quality_score > diversity_score + 15 else 'diversity-focused' if diversity_score > quality_score + 15 else 'balanced',
            'recommendations': self._get_sampling_recommendations(temperature, top_p, top_k, cfg_scale)
        }

    def estimate_audio_duration(self, num_tokens: int, sample_rate: int = 44100, ratio: int = 512) -> Dict[str, Any]:
        """Estimate audio duration from token count."""
        num_samples = num_tokens * ratio
        duration_seconds = num_samples / sample_rate
        duration_minutes = duration_seconds / 60

        return {
            'num_tokens': num_tokens,
            'sample_rate': sample_rate,
            'ratio': ratio,
            'num_samples': num_samples,
            'duration_seconds': duration_seconds,
            'duration_minutes': duration_minutes,
            'duration_formatted': self._format_duration(duration_seconds)
        }

    def get_generation_summary(self, text: str, max_tokens: int, temperature: float, top_p: float, cfg_scale: float) -> Dict[str, Any]:
        """Comprehensive generation configuration summary."""
        text_len = len(text)

        # Default Dia config: 9 channels, batch_size=1
        profile = self.profile_generation_params(text_len, max_tokens, 9, 1)

        # Assume 50 tokens/sec (rough estimate for 1.6B model)
        timing = self.estimate_generation_time(max_tokens, 50)

        # Sampling analysis (top_k=50 assumed)
        sampling = self.analyze_sampling_config(temperature, top_p, 50, cfg_scale)

        # Audio duration
        audio = self.estimate_audio_duration(max_tokens)

        return {
            'input': {
                'text': text[:100] + '...' if len(text) > 100 else text,
                'text_length': text_len,
                'max_tokens': max_tokens
            },
            'compute_profile': profile,
            'timing_estimate': timing,
            'sampling_analysis': sampling,
            'audio_duration': audio,
            'overall_quality': self._assess_overall_quality(sampling, timing)
        }

    def _classify_speed(self, realtime_factor: float) -> str:
        """Classify generation speed."""
        if realtime_factor >= 2.0:
            return 'very fast (2x+ realtime)'
        elif realtime_factor >= 1.0:
            return 'realtime'
        elif realtime_factor >= 0.5:
            return 'slow (2x slower than realtime)'
        else:
            return 'very slow (>2x slower than realtime)'

    def _format_duration(self, seconds: float) -> str:
        """Format duration as MM:SS."""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"

    def _get_sampling_recommendations(self, temperature: float, top_p: float, top_k: int, cfg_scale: float) -> List[str]:
        """Get sampling configuration recommendations."""
        recommendations = []

        if temperature > 1.5:
            recommendations.append("Temperature very high - may produce incoherent output")
        elif temperature < 0.5:
            recommendations.append("Temperature very low - may produce repetitive output")

        if top_p < 0.7:
            recommendations.append("Top-p very restrictive - consider increasing for more diversity")

        if cfg_scale < 1.0:
            recommendations.append("CFG scale < 1.0 - unconditional generation may dominate")
        elif cfg_scale > 3.0:
            recommendations.append("CFG scale > 3.0 - may over-emphasize conditioning")

        if not recommendations:
            recommendations.append("Configuration looks well-balanced")

        return recommendations

    def _assess_overall_quality(self, sampling: Dict[str, Any], timing: Dict[str, Any]) -> str:
        """Assess overall generation quality."""
        quality = sampling['quality_score']
        is_realtime = timing['is_realtime']

        if quality >= 70 and is_realtime:
            return 'excellent'
        elif quality >= 60:
            return 'good'
        elif quality >= 40:
            return 'acceptable'
        else:
            return 'needs improvement'
