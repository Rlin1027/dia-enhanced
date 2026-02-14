"""
Optimization utilities for Dia TTS model.

This module provides optimization tools for generation parameters, sampling strategies,
cache usage, memory management, and batch processing.
"""

import math
from typing import Dict, List, Optional, Union, Any


class GenerationOptimizer:
    """Optimize generation parameters for different use cases."""

    def optimize_for_quality(self, base_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Get quality-optimized generation parameters.

        Args:
            base_config: Optional base configuration to merge with

        Returns:
            Dict with recommended parameters for quality
        """
        quality_config = {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 100,
            "cfg_scale": 3.0,
            "max_tokens": 2048,
            "use_cfg": True,
            "reasoning": "Lower temperature (0.7) for stability, high top_p (0.95) for diversity, moderate top_k, strong CFG (3.0) for quality"
        }

        if base_config:
            quality_config.update(base_config)

        return quality_config

    def optimize_for_speed(self, base_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Get speed-optimized generation parameters.

        Args:
            base_config: Optional base configuration to merge with

        Returns:
            Dict with speed-optimized parameters
        """
        speed_config = {
            "temperature": 1.0,
            "top_p": 0.9,
            "top_k": 50,
            "cfg_scale": 1.5,
            "max_tokens": 1024,
            "use_cfg": False,
            "reasoning": "Higher temperature (1.0) for faster sampling, lower top_k (50) for less computation, disabled CFG to avoid 2x batch overhead"
        }

        if base_config:
            speed_config.update(base_config)

        return speed_config

    def optimize_for_dialogue(self, num_speakers: int = 2) -> Dict[str, Any]:
        """
        Get dialogue-optimized generation parameters.

        Args:
            num_speakers: Number of speakers in dialogue

        Returns:
            Dict with dialogue-optimized parameters
        """
        # Adjust parameters based on number of speakers
        cfg_scale = 2.5 + (num_speakers - 2) * 0.2  # Increase CFG for more speakers
        max_tokens = min(1536, 1024 + (num_speakers - 2) * 128)

        return {
            "temperature": 0.8,
            "top_p": 0.92,
            "top_k": 80,
            "cfg_scale": cfg_scale,
            "max_tokens": max_tokens,
            "use_cfg": True,
            "num_speakers": num_speakers,
            "reasoning": f"Balanced temperature (0.8) for natural dialogue, moderate diversity, CFG adjusted for {num_speakers} speakers"
        }

    def analyze_parameter_impact(self, param_name: str, values: List[Union[float, int]]) -> List[Dict[str, Any]]:
        """
        Analyze the impact of different parameter values.

        Args:
            param_name: Name of parameter to analyze (e.g., "temperature", "top_p")
            values: List of values to analyze

        Returns:
            List of dicts with impact analysis for each value
        """
        results = []

        for value in values:
            analysis = {
                "parameter": param_name,
                "value": value,
            }

            if param_name == "temperature":
                if value < 0.5:
                    analysis["impact"] = "Very conservative, high repetition risk"
                    analysis["quality_score"] = 6.0
                    analysis["diversity_score"] = 3.0
                elif value < 0.8:
                    analysis["impact"] = "Balanced, good quality and stability"
                    analysis["quality_score"] = 9.0
                    analysis["diversity_score"] = 7.0
                elif value < 1.2:
                    analysis["impact"] = "More diverse, slight quality variation"
                    analysis["quality_score"] = 7.5
                    analysis["diversity_score"] = 9.0
                else:
                    analysis["impact"] = "High diversity, potential quality degradation"
                    analysis["quality_score"] = 5.0
                    analysis["diversity_score"] = 10.0

            elif param_name == "top_p":
                if value < 0.7:
                    analysis["impact"] = "Very restrictive, limited diversity"
                    analysis["quality_score"] = 7.0
                    analysis["diversity_score"] = 4.0
                elif value < 0.9:
                    analysis["impact"] = "Moderate restriction, balanced"
                    analysis["quality_score"] = 8.5
                    analysis["diversity_score"] = 7.0
                else:
                    analysis["impact"] = "Minimal restriction, high diversity"
                    analysis["quality_score"] = 8.0
                    analysis["diversity_score"] = 9.5

            elif param_name == "cfg_scale":
                if value < 1.5:
                    analysis["impact"] = "Weak guidance, more natural variation"
                    analysis["quality_score"] = 6.5
                    analysis["diversity_score"] = 9.0
                elif value < 3.0:
                    analysis["impact"] = "Moderate guidance, good balance"
                    analysis["quality_score"] = 9.0
                    analysis["diversity_score"] = 7.0
                else:
                    analysis["impact"] = "Strong guidance, highly conditioned"
                    analysis["quality_score"] = 9.5
                    analysis["diversity_score"] = 5.0
            else:
                analysis["impact"] = "Unknown parameter"
                analysis["quality_score"] = 0.0
                analysis["diversity_score"] = 0.0

            results.append(analysis)

        return results

    def suggest_max_tokens(self, text: str, target_duration_seconds: Optional[float] = None) -> Dict[str, Any]:
        """
        Suggest optimal max_tokens based on text and target duration.

        Args:
            text: Input text
            target_duration_seconds: Target audio duration in seconds

        Returns:
            Dict with recommended max_tokens and reasoning
        """
        text_len = len(text)

        # Estimate audio tokens per character (Dia ratio is ~512 samples per token at 44100Hz)
        # Average speech rate: ~150 words/min = 2.5 words/sec = ~12.5 chars/sec
        # At 44100Hz with ratio 512: ~86 audio tokens per second
        # So roughly 6-7 audio tokens per text character
        tokens_per_char = 6.5

        if target_duration_seconds:
            # 44100 samples/sec, ratio 512 = ~86 tokens/sec
            tokens_per_second = 44100 / 512
            suggested_tokens = int(target_duration_seconds * tokens_per_second)
            reasoning = f"Based on target duration {target_duration_seconds}s at 44.1kHz (ratio 512)"
        else:
            # Estimate from text length
            suggested_tokens = int(text_len * tokens_per_char)
            # Add 20% buffer for natural pauses and variation
            suggested_tokens = int(suggested_tokens * 1.2)
            reasoning = f"Based on text length ({text_len} chars) with 20% buffer"

        # Clamp to reasonable range
        suggested_tokens = max(256, min(suggested_tokens, 3072))

        return {
            "suggested_max_tokens": suggested_tokens,
            "text_length": text_len,
            "target_duration_seconds": target_duration_seconds,
            "estimated_duration_seconds": suggested_tokens / (44100 / 512),
            "reasoning": reasoning
        }


class SamplingOptimizer:
    """Optimize sampling strategies for TTS generation."""

    def analyze_temperature_range(self, min_temp: float = 0.0, max_temp: float = 2.0, steps: int = 10) -> List[Dict[str, Any]]:
        """
        Analyze temperature range impact.

        Args:
            min_temp: Minimum temperature
            max_temp: Maximum temperature
            steps: Number of steps in range

        Returns:
            List of dicts with temperature analysis
        """
        results = []

        if steps <= 1:
            temps = [min_temp]
        else:
            step_size = (max_temp - min_temp) / (steps - 1)
            temps = [min_temp + i * step_size for i in range(steps)]

        for temp in temps:
            # Calculate diversity score (increases with temperature)
            diversity = min(10.0, (temp / 1.0) * 7.0 + 3.0)

            # Calculate stability score (decreases with temperature)
            stability = max(0.0, 10.0 - (temp / 1.0) * 5.0)

            # Quality score peaks around 0.7-0.9
            if temp < 0.5:
                quality = 6.0 + temp * 6.0
            elif temp < 1.0:
                quality = 9.0 + (1.0 - temp) * 1.0
            else:
                quality = max(3.0, 9.0 - (temp - 1.0) * 4.0)

            results.append({
                "temperature": round(temp, 2),
                "diversity_score": round(diversity, 1),
                "stability_score": round(stability, 1),
                "quality_score": round(quality, 1),
                "recommended_use": self._get_temp_recommendation(temp)
            })

        return results

    def _get_temp_recommendation(self, temp: float) -> str:
        """Get recommendation for temperature value."""
        if temp < 0.5:
            return "Very conservative, use for precise reproduction"
        elif temp < 0.8:
            return "Balanced, recommended for most use cases"
        elif temp < 1.2:
            return "Creative, good for varied outputs"
        else:
            return "Experimental, high variation"

    def optimize_top_p_top_k(self, top_p: float, top_k: int, vocab_size: int = 1028) -> Dict[str, Any]:
        """
        Optimize top_p and top_k values.

        Args:
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling limit
            vocab_size: Vocabulary size

        Returns:
            Dict with optimized values and reasoning
        """
        # Check if top_k is too restrictive relative to vocab
        vocab_coverage = top_k / vocab_size

        optimized_top_p = top_p
        optimized_top_k = top_k
        recommendations = []

        if vocab_coverage < 0.05:  # Less than 5% of vocab
            optimized_top_k = max(top_k, int(vocab_size * 0.05))
            recommendations.append(f"Increased top_k to {optimized_top_k} (5% of vocab) to avoid over-restriction")

        if vocab_coverage > 0.5:  # More than 50% of vocab
            optimized_top_k = int(vocab_size * 0.3)
            recommendations.append(f"Reduced top_k to {optimized_top_k} (30% of vocab) for efficiency")

        if top_p < 0.7:
            optimized_top_p = 0.85
            recommendations.append(f"Increased top_p to {optimized_top_p} for better diversity")

        if top_p > 0.98:
            optimized_top_p = 0.95
            recommendations.append(f"Reduced top_p to {optimized_top_p} to filter low-probability tokens")

        # Effective sampling size is min(top_k, tokens in top_p mass)
        # Estimate tokens in top_p mass assuming Zipfian distribution
        estimated_top_p_tokens = int(-vocab_size * math.log(1 - top_p))
        effective_size = min(optimized_top_k, estimated_top_p_tokens)

        return {
            "original_top_p": top_p,
            "original_top_k": top_k,
            "optimized_top_p": optimized_top_p,
            "optimized_top_k": optimized_top_k,
            "vocab_size": vocab_size,
            "vocab_coverage": round(vocab_coverage, 3),
            "estimated_top_p_tokens": estimated_top_p_tokens,
            "effective_sampling_size": effective_size,
            "recommendations": recommendations if recommendations else ["Current values are well-balanced"]
        }

    def analyze_cfg_scale(self, cfg_scale: float, num_steps: int = 5) -> Dict[str, Any]:
        """
        Analyze CFG scale impact.

        Args:
            cfg_scale: Current CFG scale
            num_steps: Number of analysis steps

        Returns:
            Dict analyzing CFG impact
        """
        # Generate range around current value
        min_scale = max(1.0, cfg_scale - 1.0)
        max_scale = cfg_scale + 1.0

        scales = []
        if num_steps <= 1:
            scales = [cfg_scale]
        else:
            step = (max_scale - min_scale) / (num_steps - 1)
            scales = [min_scale + i * step for i in range(num_steps)]

        analysis_points = []
        for scale in scales:
            # Quality increases with CFG but plateaus
            quality = min(10.0, 6.0 + scale * 1.2)

            # Diversity decreases with CFG
            diversity = max(2.0, 10.0 - scale * 1.5)

            # Compute cost doubles with CFG
            compute_multiplier = 2.0 if scale > 1.0 else 1.0

            analysis_points.append({
                "cfg_scale": round(scale, 2),
                "quality_score": round(quality, 1),
                "diversity_score": round(diversity, 1),
                "compute_multiplier": compute_multiplier
            })

        return {
            "current_cfg_scale": cfg_scale,
            "analysis": analysis_points,
            "recommendation": self._get_cfg_recommendation(cfg_scale),
            "note": "CFG doubles batch size (unconditional + conditional paths)"
        }

    def _get_cfg_recommendation(self, cfg_scale: float) -> str:
        """Get recommendation for CFG scale."""
        if cfg_scale < 1.5:
            return "Low guidance, more natural variation but less conditioning"
        elif cfg_scale < 3.0:
            return "Moderate guidance, good balance for most use cases"
        else:
            return "High guidance, strong conditioning but reduced diversity"

    def suggest_sampling_strategy(self, use_case: str) -> Dict[str, Any]:
        """
        Suggest sampling strategy for specific use case.

        Args:
            use_case: Use case ("narration", "dialogue", "voice_clone", "creative", "fast")

        Returns:
            Dict with recommended strategy
        """
        strategies = {
            "narration": {
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 100,
                "cfg_scale": 3.0,
                "reasoning": "Stable and high-quality for long-form narration"
            },
            "dialogue": {
                "temperature": 0.8,
                "top_p": 0.92,
                "top_k": 80,
                "cfg_scale": 2.5,
                "reasoning": "Balanced diversity for natural conversation"
            },
            "voice_clone": {
                "temperature": 0.6,
                "top_p": 0.9,
                "top_k": 120,
                "cfg_scale": 3.5,
                "reasoning": "Conservative with strong guidance to match reference voice"
            },
            "creative": {
                "temperature": 1.1,
                "top_p": 0.96,
                "top_k": 150,
                "cfg_scale": 2.0,
                "reasoning": "Higher diversity for creative/experimental outputs"
            },
            "fast": {
                "temperature": 1.0,
                "top_p": 0.9,
                "top_k": 50,
                "cfg_scale": 1.0,
                "reasoning": "Optimized for speed with disabled CFG"
            }
        }

        strategy = strategies.get(use_case.lower())
        if not strategy:
            strategy = {
                "temperature": 0.8,
                "top_p": 0.93,
                "top_k": 80,
                "cfg_scale": 2.5,
                "reasoning": "Default balanced strategy"
            }

        strategy["use_case"] = use_case
        return strategy

    def estimate_sampling_diversity(self, temperature: float, top_p: float, top_k: int, vocab_size: int = 1028) -> Dict[str, Any]:
        """
        Estimate sampling diversity metrics.

        Args:
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            top_k: Top-k limit
            vocab_size: Vocabulary size

        Returns:
            Dict with diversity metrics
        """
        # Estimate effective vocabulary size
        estimated_top_p_size = int(-vocab_size * math.log(1 - top_p) if top_p < 1.0 else vocab_size)
        effective_vocab = min(top_k, estimated_top_p_size, vocab_size)

        # Diversity score based on multiple factors
        temp_factor = min(1.0, temperature / 1.0)  # Normalized to 1.0
        vocab_factor = effective_vocab / vocab_size

        diversity_score = (temp_factor * 0.6 + vocab_factor * 0.4) * 10.0

        # Entropy estimate (higher with more temperature and larger effective vocab)
        # H ≈ log2(effective_vocab) * temp_factor
        entropy = math.log2(max(1, effective_vocab)) * temp_factor

        return {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "vocab_size": vocab_size,
            "effective_vocab_size": effective_vocab,
            "diversity_score": round(diversity_score, 2),
            "estimated_entropy": round(entropy, 2),
            "vocab_coverage": round(vocab_factor, 3)
        }


class CacheOptimizer:
    """Optimize KV cache usage for Dia model."""

    def estimate_cache_size(
        self,
        batch_size: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        max_len: int,
        dtype_bytes: int = 4
    ) -> Dict[str, Any]:
        """
        Estimate KV cache memory size.

        Args:
            batch_size: Batch size
            num_layers: Number of transformer layers
            num_heads: Number of attention heads (for KV)
            head_dim: Dimension per head
            max_len: Maximum sequence length
            dtype_bytes: Bytes per element (4 for float32, 2 for float16)

        Returns:
            Dict with cache size estimates
        """
        # KV cache: 2 (K+V) * batch * layers * heads * max_len * head_dim * dtype_bytes
        total_elements = 2 * batch_size * num_layers * num_heads * max_len * head_dim
        total_bytes = total_elements * dtype_bytes

        total_mb = total_bytes / (1024 ** 2)
        total_gb = total_bytes / (1024 ** 3)

        # Per-layer size
        per_layer_bytes = 2 * batch_size * num_heads * max_len * head_dim * dtype_bytes
        per_layer_mb = per_layer_bytes / (1024 ** 2)

        return {
            "batch_size": batch_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "max_len": max_len,
            "dtype_bytes": dtype_bytes,
            "total_elements": total_elements,
            "total_bytes": total_bytes,
            "total_mb": round(total_mb, 2),
            "total_gb": round(total_gb, 4),
            "per_layer_mb": round(per_layer_mb, 2)
        }

    def optimize_cache_allocation(
        self,
        encoder_config: Dict[str, Any],
        decoder_config: Dict[str, Any],
        batch_size: int,
        max_tokens: int
    ) -> Dict[str, Any]:
        """
        Optimize cache allocation for encoder and decoder.

        Args:
            encoder_config: Encoder configuration
            decoder_config: Decoder configuration
            batch_size: Batch size
            max_tokens: Maximum audio tokens to generate

        Returns:
            Dict with optimal allocation
        """
        # Encoder cache (text is typically much shorter)
        encoder_max_len = encoder_config.get("max_position_embeddings", 1024)
        encoder_cache = self.estimate_cache_size(
            batch_size=batch_size,
            num_layers=encoder_config["num_hidden_layers"],
            num_heads=encoder_config.get("num_key_value_heads", encoder_config["num_attention_heads"]),
            head_dim=encoder_config.get("head_dim", encoder_config["hidden_size"] // encoder_config["num_attention_heads"]),
            max_len=encoder_max_len,
            dtype_bytes=4
        )

        # Decoder cache (audio can be much longer)
        decoder_max_len = min(max_tokens, decoder_config.get("max_position_embeddings", 3072))
        decoder_cache = self.estimate_cache_size(
            batch_size=batch_size,
            num_layers=decoder_config["num_hidden_layers"],
            num_heads=decoder_config.get("num_key_value_heads", decoder_config["num_attention_heads"]),
            head_dim=decoder_config.get("head_dim", decoder_config["hidden_size"] // decoder_config["num_attention_heads"]),
            max_len=decoder_max_len,
            dtype_bytes=4
        )

        total_cache_mb = encoder_cache["total_mb"] + decoder_cache["total_mb"]
        total_cache_gb = total_cache_mb / 1024

        return {
            "batch_size": batch_size,
            "max_tokens": max_tokens,
            "encoder_cache_mb": encoder_cache["total_mb"],
            "decoder_cache_mb": decoder_cache["total_mb"],
            "total_cache_mb": round(total_cache_mb, 2),
            "total_cache_gb": round(total_cache_gb, 4),
            "encoder_details": encoder_cache,
            "decoder_details": decoder_cache,
            "recommendation": f"Decoder cache dominates at {decoder_cache['total_mb']:.1f}MB ({decoder_cache['total_mb']/total_cache_mb*100:.1f}%)"
        }

    def suggest_cache_strategy(self, available_memory_gb: float, model_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Suggest cache strategy based on available memory.

        Args:
            available_memory_gb: Available GPU memory in GB
            model_config: Combined model config with encoder/decoder

        Returns:
            Dict with strategy recommendations
        """
        encoder_config = model_config.get("encoder", {})
        decoder_config = model_config.get("decoder", {})

        # Test different strategies
        strategies = []

        # Strategy 1: Full precision, batch=1
        cache1 = self.optimize_cache_allocation(encoder_config, decoder_config, batch_size=1, max_tokens=2048)
        strategies.append({
            "name": "conservative",
            "batch_size": 1,
            "dtype": "float32",
            "max_tokens": 2048,
            "cache_mb": cache1["total_cache_mb"],
            "cache_gb": cache1["total_cache_gb"]
        })

        # Strategy 2: Half precision, batch=2
        cache2_mb = cache1["total_cache_mb"] * 2 * 0.5  # 2x batch, 0.5x dtype
        strategies.append({
            "name": "balanced",
            "batch_size": 2,
            "dtype": "float16",
            "max_tokens": 2048,
            "cache_mb": cache2_mb,
            "cache_gb": cache2_mb / 1024
        })

        # Strategy 3: Half precision, batch=4
        cache3_mb = cache1["total_cache_mb"] * 4 * 0.5
        strategies.append({
            "name": "throughput",
            "batch_size": 4,
            "dtype": "float16",
            "max_tokens": 2048,
            "cache_mb": cache3_mb,
            "cache_gb": cache3_mb / 1024
        })

        # Find best strategy that fits
        recommended = None
        for strategy in strategies:
            if strategy["cache_gb"] <= available_memory_gb * 0.3:  # Use max 30% of memory for cache
                recommended = strategy

        if not recommended:
            recommended = strategies[0]  # Fall back to most conservative

        return {
            "available_memory_gb": available_memory_gb,
            "recommended_strategy": recommended["name"],
            "recommended_config": recommended,
            "all_strategies": strategies,
            "note": "Cache should use <30% of available memory to leave room for model weights and activations"
        }

    def analyze_cache_utilization(self, actual_len: int, max_len: int, batch_size: int) -> Dict[str, Any]:
        """
        Analyze cache utilization efficiency.

        Args:
            actual_len: Actual sequence length used
            max_len: Maximum sequence length allocated
            batch_size: Batch size

        Returns:
            Dict with utilization analysis
        """
        utilization_ratio = actual_len / max_len if max_len > 0 else 0.0
        wasted_ratio = 1.0 - utilization_ratio

        # Estimate wasted memory
        wasted_positions = (max_len - actual_len) * batch_size

        efficiency_score = utilization_ratio * 10.0

        return {
            "actual_len": actual_len,
            "max_len": max_len,
            "batch_size": batch_size,
            "utilization_ratio": round(utilization_ratio, 3),
            "wasted_ratio": round(wasted_ratio, 3),
            "wasted_positions": wasted_positions,
            "efficiency_score": round(efficiency_score, 1),
            "recommendation": self._get_utilization_recommendation(utilization_ratio)
        }

    def _get_utilization_recommendation(self, ratio: float) -> str:
        """Get recommendation based on utilization ratio."""
        if ratio < 0.3:
            return "Very low utilization, consider reducing max_len"
        elif ratio < 0.6:
            return "Moderate utilization, some waste acceptable"
        else:
            return "Good utilization, cache is well-sized"

    def compare_cache_strategies(self, configs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Compare different cache configurations.

        Args:
            configs: List of config dicts with batch_size, num_layers, num_heads, head_dim, max_len, dtype_bytes

        Returns:
            List of comparison results
        """
        results = []

        for i, config in enumerate(configs):
            cache_info = self.estimate_cache_size(
                batch_size=config["batch_size"],
                num_layers=config["num_layers"],
                num_heads=config["num_heads"],
                head_dim=config["head_dim"],
                max_len=config["max_len"],
                dtype_bytes=config.get("dtype_bytes", 4)
            )

            results.append({
                "config_id": i,
                "config": config,
                "cache_mb": cache_info["total_mb"],
                "cache_gb": cache_info["total_gb"],
                "per_layer_mb": cache_info["per_layer_mb"]
            })

        # Sort by total cache size
        results.sort(key=lambda x: x["cache_mb"])

        return results


class MemoryOptimizer:
    """Optimize memory usage for Dia model."""

    def estimate_model_memory(
        self,
        encoder_config: Dict[str, Any],
        decoder_config: Dict[str, Any],
        dtype_bytes: int = 4
    ) -> Dict[str, Any]:
        """
        Estimate model parameter memory.

        Args:
            encoder_config: Encoder configuration
            decoder_config: Decoder configuration
            dtype_bytes: Bytes per parameter (4 for float32, 2 for float16)

        Returns:
            Dict with memory breakdown
        """
        # Encoder parameters
        enc_hidden = encoder_config["hidden_size"]
        enc_intermediate = encoder_config.get("intermediate_size", enc_hidden * 4)
        enc_layers = encoder_config["num_hidden_layers"]
        enc_vocab = encoder_config.get("vocab_size", 256)
        enc_heads = encoder_config["num_attention_heads"]
        enc_max_pos = encoder_config.get("max_position_embeddings", 1024)

        # Encoder: embed + pos_embed + layers * (attn + mlp) + final_norm
        enc_embed = enc_vocab * enc_hidden
        enc_pos_embed = enc_max_pos * enc_hidden
        enc_attn_per_layer = 4 * enc_hidden * enc_hidden  # Q, K, V, O projections
        enc_mlp_per_layer = 2 * enc_hidden * enc_intermediate  # up + down
        enc_layer_params = enc_layers * (enc_attn_per_layer + enc_mlp_per_layer + 2 * enc_hidden)  # +norms
        enc_total = enc_embed + enc_pos_embed + enc_layer_params + enc_hidden

        # Decoder parameters
        dec_hidden = decoder_config["hidden_size"]
        dec_intermediate = decoder_config.get("intermediate_size", dec_hidden * 4)
        dec_layers = decoder_config["num_hidden_layers"]
        dec_vocab = decoder_config.get("vocab_size", 1028)
        dec_heads = decoder_config["num_attention_heads"]
        dec_channels = decoder_config.get("num_channels", 9)
        dec_max_pos = decoder_config.get("max_position_embeddings", 3072)

        # Decoder: channel_embeds + pos_embed + layers * (self_attn + cross_attn + mlp) + final + lm_head
        dec_channel_embeds = dec_channels * dec_vocab * dec_hidden
        dec_pos_embed = dec_max_pos * dec_hidden
        dec_self_attn_per_layer = 4 * dec_hidden * dec_hidden
        dec_cross_attn_per_layer = 4 * dec_hidden * dec_hidden  # Q from decoder, KV from encoder (simplified)
        dec_mlp_per_layer = 2 * dec_hidden * dec_intermediate
        dec_layer_params = dec_layers * (dec_self_attn_per_layer + dec_cross_attn_per_layer + dec_mlp_per_layer + 3 * dec_hidden)
        dec_lm_head = dec_hidden * dec_vocab * dec_channels
        dec_total = dec_channel_embeds + dec_pos_embed + dec_layer_params + dec_hidden + dec_lm_head

        total_params = enc_total + dec_total
        total_bytes = total_params * dtype_bytes
        total_mb = total_bytes / (1024 ** 2)
        total_gb = total_bytes / (1024 ** 3)

        enc_mb = (enc_total * dtype_bytes) / (1024 ** 2)
        dec_mb = (dec_total * dtype_bytes) / (1024 ** 2)

        return {
            "encoder_params": enc_total,
            "decoder_params": dec_total,
            "total_params": total_params,
            "dtype_bytes": dtype_bytes,
            "encoder_mb": round(enc_mb, 2),
            "decoder_mb": round(dec_mb, 2),
            "total_mb": round(total_mb, 2),
            "total_gb": round(total_gb, 4),
            "breakdown": {
                "encoder_embedding": round((enc_embed * dtype_bytes) / (1024 ** 2), 2),
                "encoder_layers": round((enc_layer_params * dtype_bytes) / (1024 ** 2), 2),
                "decoder_embedding": round((dec_channel_embeds * dtype_bytes) / (1024 ** 2), 2),
                "decoder_layers": round((dec_layer_params * dtype_bytes) / (1024 ** 2), 2),
                "decoder_lm_head": round((dec_lm_head * dtype_bytes) / (1024 ** 2), 2)
            }
        }

    def estimate_inference_memory(
        self,
        model_config: Dict[str, Any],
        batch_size: int,
        text_len: int,
        max_audio_tokens: int
    ) -> Dict[str, Any]:
        """
        Estimate peak inference memory.

        Args:
            model_config: Combined model config
            batch_size: Batch size
            text_len: Text sequence length
            max_audio_tokens: Maximum audio tokens

        Returns:
            Dict with peak memory estimate
        """
        encoder_config = model_config.get("encoder", {})
        decoder_config = model_config.get("decoder", {})

        # Model weights
        model_mem = self.estimate_model_memory(encoder_config, decoder_config, dtype_bytes=4)

        # KV cache
        cache_opt = CacheOptimizer()
        cache_mem = cache_opt.optimize_cache_allocation(
            encoder_config, decoder_config, batch_size, max_audio_tokens
        )

        # Activations (rough estimate)
        # Encoder: batch * text_len * hidden * layers * ~4 (intermediate activations)
        enc_hidden = encoder_config.get("hidden_size", 1024)
        enc_layers = encoder_config.get("num_hidden_layers", 12)
        enc_activations_mb = (batch_size * text_len * enc_hidden * enc_layers * 4 * 4) / (1024 ** 2)

        # Decoder: batch * max_audio_tokens * hidden * layers * ~4
        dec_hidden = decoder_config.get("hidden_size", 2048)
        dec_layers = decoder_config.get("num_hidden_layers", 18)
        dec_activations_mb = (batch_size * max_audio_tokens * dec_hidden * dec_layers * 4 * 4) / (1024 ** 2)

        total_activations_mb = enc_activations_mb + dec_activations_mb

        # Total peak memory
        total_mb = model_mem["total_mb"] + cache_mem["total_cache_mb"] + total_activations_mb
        total_gb = total_mb / 1024

        return {
            "batch_size": batch_size,
            "text_len": text_len,
            "max_audio_tokens": max_audio_tokens,
            "model_memory_mb": model_mem["total_mb"],
            "cache_memory_mb": cache_mem["total_cache_mb"],
            "activations_memory_mb": round(total_activations_mb, 2),
            "peak_memory_mb": round(total_mb, 2),
            "peak_memory_gb": round(total_gb, 4),
            "breakdown_pct": {
                "model": round(model_mem["total_mb"] / total_mb * 100, 1),
                "cache": round(cache_mem["total_cache_mb"] / total_mb * 100, 1),
                "activations": round(total_activations_mb / total_mb * 100, 1)
            }
        }

    def suggest_batch_size(
        self,
        available_memory_gb: float,
        model_config: Dict[str, Any],
        max_tokens: int
    ) -> Dict[str, Any]:
        """
        Suggest optimal batch size for available memory.

        Args:
            available_memory_gb: Available GPU memory
            model_config: Combined model config
            max_tokens: Maximum audio tokens

        Returns:
            Dict with recommended batch size
        """
        # Binary search for max batch size that fits
        low, high = 1, 32
        best_batch = 1

        text_len = 256  # Assume typical text length

        while low <= high:
            mid = (low + high) // 2
            mem = self.estimate_inference_memory(model_config, mid, text_len, max_tokens)

            # Use 80% of available memory to leave headroom
            if mem["peak_memory_gb"] <= available_memory_gb * 0.8:
                best_batch = mid
                low = mid + 1
            else:
                high = mid - 1

        # Get memory usage for recommended batch
        recommended_mem = self.estimate_inference_memory(model_config, best_batch, text_len, max_tokens)

        return {
            "available_memory_gb": available_memory_gb,
            "recommended_batch_size": best_batch,
            "estimated_memory_gb": recommended_mem["peak_memory_gb"],
            "memory_utilization": round(recommended_mem["peak_memory_gb"] / available_memory_gb * 100, 1),
            "max_tokens": max_tokens,
            "note": "Recommendation uses 80% of available memory for safety"
        }

    def analyze_memory_bottlenecks(
        self,
        model_config: Dict[str, Any],
        batch_size: int
    ) -> List[Dict[str, Any]]:
        """
        Analyze memory bottlenecks.

        Args:
            model_config: Combined model config
            batch_size: Batch size

        Returns:
            List of bottleneck analysis
        """
        encoder_config = model_config.get("encoder", {})
        decoder_config = model_config.get("decoder", {})

        bottlenecks = []

        # Check decoder size vs encoder
        dec_hidden = decoder_config.get("hidden_size", 2048)
        enc_hidden = encoder_config.get("hidden_size", 1024)

        if dec_hidden >= enc_hidden * 1.5:
            bottlenecks.append({
                "component": "decoder_hidden_size",
                "value": dec_hidden,
                "severity": "medium",
                "description": f"Decoder hidden size ({dec_hidden}) is {dec_hidden/enc_hidden:.1f}x larger than encoder ({enc_hidden})"
            })

        # Check number of channels
        num_channels = decoder_config.get("num_channels", 9)
        if num_channels > 1:
            bottlenecks.append({
                "component": "num_audio_channels",
                "value": num_channels,
                "severity": "high",
                "description": f"Multi-channel audio ({num_channels} channels) increases memory by {num_channels}x for embeddings and LM head"
            })

        # Check decoder layers
        dec_layers = decoder_config.get("num_hidden_layers", 18)
        enc_layers = encoder_config.get("num_hidden_layers", 12)

        if dec_layers >= enc_layers * 1.2:
            bottlenecks.append({
                "component": "decoder_layers",
                "value": dec_layers,
                "severity": "medium",
                "description": f"Decoder has {dec_layers} layers ({dec_layers/enc_layers:.1f}x more than encoder's {enc_layers})"
            })

        # Check batch size with CFG
        if batch_size > 1:
            bottlenecks.append({
                "component": "cfg_batching",
                "value": batch_size * 2,
                "severity": "high",
                "description": f"CFG doubles effective batch size to {batch_size * 2}, significantly increasing memory"
            })

        # Check max sequence lengths
        dec_max_pos = decoder_config.get("max_position_embeddings", 3072)
        if dec_max_pos > 2048:
            bottlenecks.append({
                "component": "decoder_max_length",
                "value": dec_max_pos,
                "severity": "medium",
                "description": f"Long decoder sequences ({dec_max_pos}) increase KV cache size quadratically"
            })

        return bottlenecks

    def optimize_dtype(
        self,
        current_dtype: str = "float32",
        target: str = "speed"
    ) -> Dict[str, Any]:
        """
        Recommend optimal dtype for target objective.

        Args:
            current_dtype: Current dtype ("float32", "float16", "bfloat16")
            target: Optimization target ("speed", "memory", "quality")

        Returns:
            Dict with recommended dtype
        """
        dtype_info = {
            "float32": {"bytes": 4, "precision": "high", "speed": "slow", "memory": "high"},
            "float16": {"bytes": 2, "precision": "medium", "speed": "fast", "memory": "low"},
            "bfloat16": {"bytes": 2, "precision": "medium-high", "speed": "fast", "memory": "low"},
            "int8": {"bytes": 1, "precision": "low", "speed": "very_fast", "memory": "very_low"}
        }

        recommendations = {
            "speed": {
                "dtype": "float16",
                "reasoning": "float16 offers best speed/quality tradeoff with GPU acceleration"
            },
            "memory": {
                "dtype": "float16",
                "reasoning": "float16 reduces memory by 50% vs float32 with minimal quality loss"
            },
            "quality": {
                "dtype": "bfloat16",
                "reasoning": "bfloat16 provides better numerical stability than float16 while maintaining speed"
            }
        }

        recommendation = recommendations.get(target, recommendations["speed"])

        current_bytes = dtype_info[current_dtype]["bytes"]
        recommended_bytes = dtype_info[recommendation["dtype"]]["bytes"]
        memory_reduction = (1 - recommended_bytes / current_bytes) * 100

        return {
            "current_dtype": current_dtype,
            "target": target,
            "recommended_dtype": recommendation["dtype"],
            "reasoning": recommendation["reasoning"],
            "memory_reduction_pct": round(memory_reduction, 1),
            "current_info": dtype_info[current_dtype],
            "recommended_info": dtype_info[recommendation["dtype"]]
        }


class BatchOptimizer:
    """Optimize batch processing for Dia model."""

    def calculate_optimal_batch_size(
        self,
        texts: List[str],
        max_memory_gb: float,
        model_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Calculate optimal batch size for given texts and memory.

        Args:
            texts: List of input texts
            max_memory_gb: Maximum available memory
            model_config: Combined model config

        Returns:
            Dict with optimal batch size
        """
        num_texts = len(texts)

        # Estimate max tokens needed
        max_text_len = max(len(text) for text in texts) if texts else 256
        estimated_audio_tokens = max_text_len * 6  # ~6 audio tokens per char
        estimated_audio_tokens = min(estimated_audio_tokens, 2048)

        # Use MemoryOptimizer to find max batch size
        mem_opt = MemoryOptimizer()
        batch_suggestion = mem_opt.suggest_batch_size(
            max_memory_gb, model_config, estimated_audio_tokens
        )

        max_batch = batch_suggestion["recommended_batch_size"]

        # Optimal batch size is min of (max_batch, num_texts, power of 2 <= max_batch)
        optimal_batch = min(max_batch, num_texts)

        # Round down to power of 2 for better GPU utilization
        if optimal_batch > 1:
            optimal_batch = 2 ** int(math.log2(optimal_batch))

        num_batches = math.ceil(num_texts / optimal_batch) if optimal_batch > 0 else 0

        return {
            "num_texts": num_texts,
            "max_memory_gb": max_memory_gb,
            "optimal_batch_size": optimal_batch,
            "num_batches": num_batches,
            "estimated_audio_tokens": estimated_audio_tokens,
            "memory_per_batch_gb": batch_suggestion["estimated_memory_gb"] if optimal_batch == max_batch else 0.0,
            "reasoning": f"Batch size {optimal_batch} fits {num_texts} texts in {num_batches} batches"
        }

    def group_by_length(self, texts: List[str], num_groups: int = 4) -> List[List[int]]:
        """
        Group texts by similar length to reduce padding waste.

        Args:
            texts: List of input texts
            num_groups: Number of groups to create

        Returns:
            List of groups (each group is list of text indices)
        """
        if not texts:
            return []

        # Create (index, length) pairs
        indexed_texts = [(i, len(text)) for i, text in enumerate(texts)]

        # Sort by length
        indexed_texts.sort(key=lambda x: x[1])

        # Split into groups
        total_texts = len(texts)
        group_size = math.ceil(total_texts / num_groups)

        groups = []
        for i in range(0, total_texts, group_size):
            group_indices = [idx for idx, _ in indexed_texts[i:i+group_size]]
            groups.append(group_indices)

        return groups

    def estimate_batch_speedup(self, batch_size: int, overhead_ratio: float = 0.1) -> Dict[str, Any]:
        """
        Estimate speedup from batching.

        Args:
            batch_size: Batch size
            overhead_ratio: Overhead ratio for batching (0.0-1.0)

        Returns:
            Dict with speedup estimates
        """
        # Theoretical speedup is batch_size, but overhead reduces it
        # Speedup = batch_size / (1 + overhead_ratio * (batch_size - 1))
        if batch_size <= 1:
            speedup = 1.0
        else:
            speedup = batch_size / (1 + overhead_ratio * (batch_size - 1))

        efficiency = speedup / batch_size * 100

        return {
            "batch_size": batch_size,
            "overhead_ratio": overhead_ratio,
            "theoretical_speedup": batch_size,
            "actual_speedup": round(speedup, 2),
            "efficiency_pct": round(efficiency, 1),
            "note": f"Batching {batch_size} items provides {speedup:.1f}x speedup ({efficiency:.0f}% efficiency)"
        }

    def analyze_padding_waste(self, texts: List[str], max_len: int = 1024) -> Dict[str, Any]:
        """
        Analyze padding waste in batch.

        Args:
            texts: List of input texts
            max_len: Maximum sequence length

        Returns:
            Dict with padding statistics
        """
        if not texts:
            return {
                "num_texts": 0,
                "max_len": max_len,
                "total_tokens": 0,
                "padded_tokens": 0,
                "wasted_tokens": 0,
                "efficiency_pct": 0.0
            }

        lengths = [len(text) for text in texts]
        actual_max = min(max(lengths), max_len)

        # Total actual tokens
        total_tokens = sum(lengths)

        # Total tokens with padding
        padded_tokens = actual_max * len(texts)

        # Wasted tokens
        wasted_tokens = padded_tokens - total_tokens

        # Efficiency
        efficiency = (total_tokens / padded_tokens * 100) if padded_tokens > 0 else 0.0

        return {
            "num_texts": len(texts),
            "max_len": max_len,
            "actual_max_len": actual_max,
            "min_len": min(lengths),
            "mean_len": round(sum(lengths) / len(lengths), 1),
            "total_tokens": total_tokens,
            "padded_tokens": padded_tokens,
            "wasted_tokens": wasted_tokens,
            "efficiency_pct": round(efficiency, 1),
            "waste_pct": round(100 - efficiency, 1)
        }

    def suggest_batch_strategy(self, num_texts: int, available_memory_gb: float) -> Dict[str, Any]:
        """
        Suggest batching strategy based on workload and memory.

        Args:
            num_texts: Number of texts to process
            available_memory_gb: Available GPU memory

        Returns:
            Dict with batching strategy recommendation
        """
        strategies = []

        # Strategy 1: Single batch (if memory allows)
        if available_memory_gb >= 8.0 and num_texts <= 8:
            strategies.append({
                "name": "single_batch",
                "batch_size": num_texts,
                "num_batches": 1,
                "pros": "Maximum GPU utilization, no batch overhead",
                "cons": "May use significant memory",
                "score": 9.0 if num_texts <= 4 else 7.0
            })

        # Strategy 2: Power-of-2 batching
        if num_texts > 1:
            batch_size = 2 ** int(math.log2(min(num_texts, 8)))
            num_batches = math.ceil(num_texts / batch_size)
            strategies.append({
                "name": "power_of_2",
                "batch_size": batch_size,
                "num_batches": num_batches,
                "pros": "Good GPU efficiency, balanced memory",
                "cons": "May have uneven last batch",
                "score": 8.5
            })

        # Strategy 3: Length-grouped batching
        if num_texts >= 4:
            strategies.append({
                "name": "length_grouped",
                "batch_size": 4,
                "num_batches": math.ceil(num_texts / 4),
                "pros": "Minimal padding waste, consistent batches",
                "cons": "Requires length-based sorting",
                "score": 9.0 if num_texts >= 8 else 7.5
            })

        # Strategy 4: Sequential (batch=1)
        strategies.append({
            "name": "sequential",
            "batch_size": 1,
            "num_batches": num_texts,
            "pros": "Minimal memory, simple implementation",
            "cons": "No batching speedup",
            "score": 5.0 if num_texts > 4 else 7.0
        })

        # Pick best strategy by score
        best_strategy = max(strategies, key=lambda x: x["score"])

        return {
            "num_texts": num_texts,
            "available_memory_gb": available_memory_gb,
            "recommended_strategy": best_strategy["name"],
            "recommended_config": best_strategy,
            "all_strategies": strategies
        }
