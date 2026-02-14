"""Benchmark utilities for Dia TTS model performance analysis.

This module provides comprehensive benchmarking capabilities for the Dia TTS model,
including generation performance, quality metrics, memory usage, and batch processing.
All metrics are computed using pure Python with no torch dependency.
"""

import math
from typing import Dict, List, Optional, Tuple, Union


class GenerationBenchmark:
    """Benchmark generation performance metrics."""

    def benchmark_config(
        self,
        text_len: int,
        max_tokens: int,
        batch_size: int,
        tokens_per_second: float = 86.0
    ) -> Dict[str, Union[float, str]]:
        """Benchmark a generation configuration.

        Args:
            text_len: Length of input text in characters
            max_tokens: Maximum number of audio tokens to generate
            batch_size: Batch size for generation
            tokens_per_second: Estimated generation speed (default: 86 tokens/s from Dia paper)

        Returns:
            Dict with estimated_time, audio_duration, rtf, throughput
        """
        if text_len <= 0 or max_tokens <= 0 or batch_size <= 0:
            raise ValueError("text_len, max_tokens, and batch_size must be positive")
        if tokens_per_second <= 0:
            raise ValueError("tokens_per_second must be positive")

        # Estimate generation time (seconds)
        estimated_time = (max_tokens * batch_size) / tokens_per_second

        # Audio duration (seconds) - sample_rate_ratio is 512
        audio_duration = max_tokens / (44100 / 512)

        # Real-time factor (RTF)
        rtf = estimated_time / audio_duration if audio_duration > 0 else float('inf')

        # Throughput (audio seconds per wall-clock second)
        throughput = (audio_duration * batch_size) / estimated_time if estimated_time > 0 else 0.0

        return {
            "text_len": text_len,
            "max_tokens": max_tokens,
            "batch_size": batch_size,
            "estimated_time": round(estimated_time, 3),
            "audio_duration": round(audio_duration, 3),
            "rtf": round(rtf, 3),
            "throughput": round(throughput, 3),
            "rating": "excellent" if rtf < 0.1 else "good" if rtf < 0.5 else "acceptable" if rtf < 1.0 else "slow"
        }

    def compare_configs(self, configs: List[Dict[str, int]]) -> List[Dict[str, Union[float, str]]]:
        """Compare multiple generation configurations.

        Args:
            configs: List of config dicts with text_len, max_tokens, batch_size

        Returns:
            List of benchmark results sorted by RTF (best first)
        """
        if not configs:
            return []

        results = []
        for config in configs:
            result = self.benchmark_config(
                config["text_len"],
                config["max_tokens"],
                config.get("batch_size", 1),
                config.get("tokens_per_second", 86.0)
            )
            results.append(result)

        # Sort by RTF (lower is better)
        return sorted(results, key=lambda x: x["rtf"])

    def estimate_rtf(self, generation_time: float, audio_duration: float) -> Dict[str, Union[float, str]]:
        """Estimate real-time factor from measured times.

        Args:
            generation_time: Wall-clock time for generation (seconds)
            audio_duration: Duration of generated audio (seconds)

        Returns:
            Dict with rtf, rating, speedup
        """
        if generation_time <= 0:
            raise ValueError("generation_time must be positive")
        if audio_duration <= 0:
            raise ValueError("audio_duration must be positive")

        rtf = generation_time / audio_duration
        speedup = 1.0 / rtf

        return {
            "rtf": round(rtf, 3),
            "speedup": round(speedup, 2),
            "rating": "excellent" if rtf < 0.1 else "good" if rtf < 0.5 else "acceptable" if rtf < 1.0 else "slow",
            "is_realtime": rtf < 1.0
        }

    def benchmark_text_lengths(
        self,
        texts: List[str],
        max_tokens: int = 3072
    ) -> Dict[str, Union[float, int, List]]:
        """Benchmark a set of texts by length distribution.

        Args:
            texts: List of input texts
            max_tokens: Maximum tokens per text

        Returns:
            Dict with length stats and efficiency metrics
        """
        if not texts:
            return {
                "count": 0,
                "min_len": 0,
                "max_len": 0,
                "mean_len": 0.0,
                "median_len": 0.0,
                "total_chars": 0,
                "length_distribution": []
            }

        lengths = [len(text) for text in texts]
        sorted_lengths = sorted(lengths)
        n = len(lengths)

        median_len = sorted_lengths[n // 2] if n % 2 == 1 else (sorted_lengths[n // 2 - 1] + sorted_lengths[n // 2]) / 2

        return {
            "count": n,
            "min_len": min(lengths),
            "max_len": max(lengths),
            "mean_len": round(sum(lengths) / n, 2),
            "median_len": round(median_len, 2),
            "total_chars": sum(lengths),
            "length_distribution": sorted_lengths,
            "estimated_total_time": round((max_tokens * n) / 86.0, 2)
        }

    def generate_benchmark_report(self, results: List[Dict]) -> Dict[str, Union[str, List]]:
        """Generate formatted benchmark report.

        Args:
            results: List of benchmark result dicts

        Returns:
            Dict with summary, rankings, recommendations
        """
        if not results:
            return {
                "summary": "No results to report",
                "rankings": [],
                "recommendations": []
            }

        best = min(results, key=lambda x: x["rtf"])
        worst = max(results, key=lambda x: x["rtf"])

        recommendations = []
        if best["rtf"] > 1.0:
            recommendations.append("All configurations are slower than real-time. Consider reducing max_tokens or using smaller batch sizes.")
        if any(r["rtf"] < 0.1 for r in results):
            recommendations.append("Some configurations achieve excellent speed (RTF < 0.1). These are optimal for interactive applications.")

        return {
            "summary": f"Benchmarked {len(results)} configurations. Best RTF: {best['rtf']}, Worst RTF: {worst['rtf']}",
            "rankings": sorted(results, key=lambda x: x["rtf"]),
            "recommendations": recommendations,
            "best_config": best,
            "worst_config": worst
        }


class QualityBenchmark:
    """Benchmark quality-related metrics."""

    def analyze_sampling_quality(
        self,
        temperature: float,
        top_p: float,
        top_k: int,
        cfg_scale: float
    ) -> Dict[str, Union[float, str]]:
        """Analyze sampling configuration quality.

        Args:
            temperature: Sampling temperature (0.0-2.0, typical 0.7-1.0)
            top_p: Nucleus sampling threshold (0.0-1.0, typical 0.9-0.95)
            top_k: Top-k filtering (0-500, typical 50-250)
            cfg_scale: Classifier-free guidance scale (1.0-5.0, typical 1.5-3.0)

        Returns:
            Dict with quality_score, diversity_score, stability_score
        """
        # Quality score: penalize extreme temperatures and cfg scales
        temp_score = 1.0 - min(abs(temperature - 0.85) / 2.0, 1.0)
        cfg_score = 1.0 - min(abs(cfg_scale - 2.0) / 3.0, 1.0)
        quality_score = (temp_score + cfg_score) / 2.0

        # Diversity score: higher temperature and top_p = more diversity
        diversity_score = min((temperature / 2.0 + top_p) / 2.0, 1.0)

        # Stability score: lower temperature and moderate cfg = more stability
        stability_score = (1.0 - temperature / 2.0) * min(cfg_scale / 5.0, 1.0)

        return {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "cfg_scale": cfg_scale,
            "quality_score": round(quality_score, 3),
            "diversity_score": round(diversity_score, 3),
            "stability_score": round(stability_score, 3),
            "overall_rating": "excellent" if quality_score > 0.8 else "good" if quality_score > 0.6 else "fair"
        }

    def compare_sampling_configs(self, configs: List[Dict[str, float]]) -> List[Dict[str, Union[float, str]]]:
        """Compare multiple sampling configurations.

        Args:
            configs: List of config dicts with temperature, top_p, top_k, cfg_scale

        Returns:
            List of quality results sorted by quality_score (best first)
        """
        if not configs:
            return []

        results = []
        for config in configs:
            result = self.analyze_sampling_quality(
                config["temperature"],
                config["top_p"],
                config["top_k"],
                config["cfg_scale"]
            )
            results.append(result)

        return sorted(results, key=lambda x: x["quality_score"], reverse=True)

    def estimate_voice_clone_quality(
        self,
        prompt_duration_seconds: float,
        text_len: int
    ) -> Dict[str, Union[float, str]]:
        """Estimate voice cloning quality based on prompt duration.

        Args:
            prompt_duration_seconds: Duration of audio prompt (seconds)
            text_len: Length of text to synthesize

        Returns:
            Dict with quality estimate and recommendations
        """
        if prompt_duration_seconds < 0 or text_len < 0:
            raise ValueError("prompt_duration_seconds and text_len must be non-negative")

        # Quality increases with prompt duration, plateaus around 10 seconds
        quality_from_duration = min(prompt_duration_seconds / 10.0, 1.0)

        # Longer texts may degrade from the prompt style
        text_factor = 1.0 if text_len < 200 else 0.9 if text_len < 500 else 0.8

        overall_quality = quality_from_duration * text_factor

        recommendations = []
        if prompt_duration_seconds < 3.0:
            recommendations.append("Prompt duration is short (<3s). Consider using a longer audio prompt for better quality.")
        if text_len > 500:
            recommendations.append("Text is very long. Voice clone quality may degrade. Consider splitting into smaller chunks.")

        return {
            "prompt_duration": prompt_duration_seconds,
            "text_len": text_len,
            "quality_estimate": round(overall_quality, 3),
            "rating": "excellent" if overall_quality > 0.8 else "good" if overall_quality > 0.6 else "fair" if overall_quality > 0.4 else "poor",
            "recommendations": recommendations
        }

    def benchmark_dialogue_quality(self, text: str, num_speakers: int) -> Dict[str, Union[int, float, str]]:
        """Benchmark dialogue-specific quality metrics.

        Args:
            text: Dialogue text with speaker tags ([S1], [S2])
            num_speakers: Number of speakers (1-2)

        Returns:
            Dict with dialogue metrics
        """
        if num_speakers not in [1, 2]:
            raise ValueError("num_speakers must be 1 or 2")

        speaker_tags = text.count("[S1]") + text.count("[S2]")
        avg_utterance_len = len(text) / max(speaker_tags, 1)

        # Quality degrades with very short or very long utterances
        utterance_quality = 1.0 if 50 <= avg_utterance_len <= 300 else 0.8 if 20 <= avg_utterance_len <= 500 else 0.6

        return {
            "num_speakers": num_speakers,
            "speaker_tags": speaker_tags,
            "avg_utterance_len": round(avg_utterance_len, 2),
            "utterance_quality": round(utterance_quality, 3),
            "rating": "good" if utterance_quality > 0.8 else "fair" if utterance_quality > 0.6 else "needs_improvement"
        }

    def get_quality_report(
        self,
        configs: List[Dict[str, float]],
        use_case: str = "general"
    ) -> Dict[str, Union[str, List]]:
        """Generate comprehensive quality report.

        Args:
            configs: List of sampling configs
            use_case: Use case (general, dialogue, voice_clone)

        Returns:
            Dict with quality analysis and recommendations
        """
        if not configs:
            return {
                "use_case": use_case,
                "summary": "No configurations to analyze",
                "recommendations": []
            }

        results = self.compare_sampling_configs(configs)
        best = results[0]

        recommendations = []
        if use_case == "dialogue":
            recommendations.append("For dialogue, use moderate temperature (0.7-0.9) and cfg_scale (2.0-3.0) for natural variation.")
        elif use_case == "voice_clone":
            recommendations.append("For voice cloning, use lower temperature (0.6-0.8) and higher cfg_scale (2.5-3.5) for consistency.")
        else:
            recommendations.append("For general TTS, use temperature 0.8-1.0 and cfg_scale 1.5-2.5.")

        return {
            "use_case": use_case,
            "summary": f"Best configuration achieves quality score {best['quality_score']}",
            "best_config": best,
            "all_results": results,
            "recommendations": recommendations
        }


class MemoryBenchmark:
    """Benchmark memory usage metrics."""

    def _estimate_model_params(self, config: Dict) -> int:
        """Estimate number of model parameters."""
        encoder = config["encoder"]
        decoder = config["decoder"]

        # Encoder params (simplified)
        enc_embed = encoder["vocab_size"] * encoder["hidden_size"]
        enc_attn = encoder["num_hidden_layers"] * encoder["hidden_size"] * encoder["hidden_size"] * 4
        enc_ffn = encoder["num_hidden_layers"] * encoder["hidden_size"] * encoder["intermediate_size"] * 2
        enc_params = enc_embed + enc_attn + enc_ffn

        # Decoder params (simplified)
        dec_embed = decoder["vocab_size"] * decoder["num_channels"] * decoder["hidden_size"]
        dec_attn = decoder["num_hidden_layers"] * decoder["hidden_size"] * decoder["hidden_size"] * 4
        dec_ffn = decoder["num_hidden_layers"] * decoder["hidden_size"] * decoder["intermediate_size"] * 2
        dec_params = dec_embed + dec_attn + dec_ffn

        return enc_params + dec_params

    def benchmark_memory_usage(
        self,
        model_config: Dict,
        batch_sizes: List[int],
        max_tokens_list: List[int]
    ) -> List[Dict[str, Union[int, float]]]:
        """Benchmark memory usage for different configurations.

        Args:
            model_config: Model configuration dict
            batch_sizes: List of batch sizes to test
            max_tokens_list: List of max_tokens to test

        Returns:
            List of memory usage estimates (GB)
        """
        results = []
        params = self._estimate_model_params(model_config)

        for batch_size in batch_sizes:
            for max_tokens in max_tokens_list:
                # Model weights (float32)
                model_memory = (params * 4) / (1024 ** 3)

                # Activations (simplified estimate)
                decoder_hidden = model_config["decoder"]["hidden_size"]
                activation_memory = (batch_size * max_tokens * decoder_hidden * 4) / (1024 ** 3)

                # KV cache (decoder only, GQA with 4 KV heads)
                num_layers = model_config["decoder"]["num_hidden_layers"]
                num_kv_heads = model_config["decoder"]["num_key_value_heads"]
                head_dim = model_config["decoder"]["head_dim"]
                kv_cache_memory = (2 * batch_size * num_layers * max_tokens * num_kv_heads * head_dim * 4) / (1024 ** 3)

                total_memory = model_memory + activation_memory + kv_cache_memory

                results.append({
                    "batch_size": batch_size,
                    "max_tokens": max_tokens,
                    "model_memory_gb": round(model_memory, 3),
                    "activation_memory_gb": round(activation_memory, 3),
                    "kv_cache_memory_gb": round(kv_cache_memory, 3),
                    "total_memory_gb": round(total_memory, 3)
                })

        return results

    def find_max_batch_size(
        self,
        model_config: Dict,
        available_memory_gb: float,
        max_tokens: int = 3072
    ) -> Dict[str, Union[int, float, str]]:
        """Find maximum batch size for available memory.

        Args:
            model_config: Model configuration dict
            available_memory_gb: Available GPU memory (GB)
            max_tokens: Maximum tokens per sample

        Returns:
            Dict with max_batch_size and memory breakdown
        """
        if available_memory_gb <= 0:
            raise ValueError("available_memory_gb must be positive")

        # Binary search for max batch size
        low, high = 1, 128
        best_batch_size = 1
        best_result = None

        while low <= high:
            mid = (low + high) // 2
            result = self.benchmark_memory_usage(model_config, [mid], [max_tokens])[0]

            if result["total_memory_gb"] <= available_memory_gb * 0.9:  # 90% safety margin
                best_batch_size = mid
                best_result = result
                low = mid + 1
            else:
                high = mid - 1

        if best_result is None:
            # Even batch_size=1 doesn't fit
            result = self.benchmark_memory_usage(model_config, [1], [max_tokens])[0]
            return {
                "max_batch_size": 0,
                "available_memory_gb": available_memory_gb,
                "required_memory_gb": result["total_memory_gb"],
                "status": "insufficient_memory"
            }

        return {
            "max_batch_size": best_batch_size,
            "available_memory_gb": available_memory_gb,
            "used_memory_gb": best_result["total_memory_gb"],
            "memory_utilization": round(best_result["total_memory_gb"] / available_memory_gb, 3),
            "status": "ok"
        }

    def compare_dtypes(
        self,
        model_config: Dict,
        batch_size: int = 1,
        max_tokens: int = 3072
    ) -> List[Dict[str, Union[str, float]]]:
        """Compare memory usage for different data types.

        Args:
            model_config: Model configuration dict
            batch_size: Batch size
            max_tokens: Maximum tokens

        Returns:
            List of memory comparisons for float32, float16, bfloat16
        """
        base_result = self.benchmark_memory_usage(model_config, [batch_size], [max_tokens])[0]

        dtypes = [
            ("float32", 1.0),
            ("float16", 0.5),
            ("bfloat16", 0.5)
        ]

        results = []
        for dtype, multiplier in dtypes:
            total_memory = base_result["total_memory_gb"] * multiplier
            results.append({
                "dtype": dtype,
                "batch_size": batch_size,
                "max_tokens": max_tokens,
                "total_memory_gb": round(total_memory, 3),
                "savings_vs_fp32": round((1.0 - multiplier) * 100, 1) if multiplier < 1.0 else 0.0
            })

        return results

    def estimate_peak_memory(
        self,
        model_config: Dict,
        batch_size: int,
        text_len: int,
        max_tokens: int
    ) -> Dict[str, Union[float, str]]:
        """Estimate peak memory during generation.

        Args:
            model_config: Model configuration dict
            batch_size: Batch size
            text_len: Input text length (characters)
            max_tokens: Maximum audio tokens

        Returns:
            Dict with peak memory breakdown
        """
        result = self.benchmark_memory_usage(model_config, [batch_size], [max_tokens])[0]

        # Add encoder activations (proportional to text length)
        encoder_hidden = model_config["encoder"]["hidden_size"]
        encoder_memory = (batch_size * text_len * encoder_hidden * 4) / (1024 ** 3)

        peak_memory = result["total_memory_gb"] + encoder_memory

        return {
            "batch_size": batch_size,
            "text_len": text_len,
            "max_tokens": max_tokens,
            "model_memory_gb": result["model_memory_gb"],
            "encoder_memory_gb": round(encoder_memory, 3),
            "decoder_memory_gb": result["activation_memory_gb"],
            "kv_cache_memory_gb": result["kv_cache_memory_gb"],
            "peak_memory_gb": round(peak_memory, 3),
            "recommendation": "Use bfloat16 to reduce memory by ~50%" if peak_memory > 8.0 else "Memory usage is reasonable"
        }

    def get_memory_report(
        self,
        model_config: Dict,
        target_memory_gb: Optional[float] = None
    ) -> Dict[str, Union[float, str, List]]:
        """Generate comprehensive memory report.

        Args:
            model_config: Model configuration dict
            target_memory_gb: Target memory budget (optional)

        Returns:
            Dict with memory analysis and recommendations
        """
        # Test standard configurations
        batch_sizes = [1, 2, 4, 8]
        max_tokens_list = [1024, 2048, 3072]

        results = self.benchmark_memory_usage(model_config, batch_sizes, max_tokens_list)

        recommendations = []
        if target_memory_gb:
            max_batch = self.find_max_batch_size(model_config, target_memory_gb, 3072)
            if max_batch["status"] == "insufficient_memory":
                recommendations.append(f"Target memory ({target_memory_gb}GB) is insufficient. Need at least {max_batch['required_memory_gb']:.1f}GB.")
            else:
                recommendations.append(f"With {target_memory_gb}GB, max batch size is {max_batch['max_batch_size']} at 3072 tokens.")

        dtype_comparison = self.compare_dtypes(model_config, 1, 3072)
        recommendations.append(f"Using float16/bfloat16 saves {dtype_comparison[1]['savings_vs_fp32']:.0f}% memory vs float32.")

        return {
            "model_params": self._estimate_model_params(model_config),
            "results": results,
            "dtype_comparison": dtype_comparison,
            "recommendations": recommendations
        }


class BatchBenchmark:
    """Benchmark batch processing efficiency."""

    def benchmark_batch_sizes(
        self,
        model_config: Dict,
        batch_sizes: List[int],
        max_tokens: int = 3072
    ) -> List[Dict[str, Union[int, float]]]:
        """Benchmark throughput for different batch sizes.

        Args:
            model_config: Model configuration dict
            batch_sizes: List of batch sizes to test
            max_tokens: Maximum tokens per sample

        Returns:
            List of throughput estimates
        """
        results = []

        for batch_size in batch_sizes:
            # Throughput scales sub-linearly with batch size
            efficiency = math.log(batch_size + 1) / math.log(batch_size + 2)
            tokens_per_second = 86.0 * batch_size * efficiency

            audio_duration = max_tokens / (44100 / 512)
            total_audio = audio_duration * batch_size
            generation_time = (max_tokens * batch_size) / tokens_per_second

            throughput = total_audio / generation_time if generation_time > 0 else 0.0

            results.append({
                "batch_size": batch_size,
                "max_tokens": max_tokens,
                "tokens_per_second": round(tokens_per_second, 2),
                "throughput": round(throughput, 2),
                "efficiency": round(efficiency, 3),
                "generation_time": round(generation_time, 2)
            })

        return results

    def analyze_batch_efficiency(
        self,
        texts: List[str],
        batch_size: int
    ) -> Dict[str, Union[int, float]]:
        """Analyze batching efficiency for a set of texts.

        Args:
            texts: List of texts to batch
            batch_size: Batch size

        Returns:
            Dict with padding waste and utilization metrics
        """
        if not texts or batch_size <= 0:
            return {
                "num_texts": len(texts),
                "batch_size": batch_size,
                "num_batches": 0,
                "padding_waste": 0.0,
                "utilization": 0.0
            }

        num_batches = (len(texts) + batch_size - 1) // batch_size
        total_slots = num_batches * batch_size
        padding_waste = (total_slots - len(texts)) / total_slots if total_slots > 0 else 0.0
        utilization = len(texts) / total_slots if total_slots > 0 else 0.0

        lengths = [len(text) for text in texts]
        max_len = max(lengths) if lengths else 0
        total_chars = sum(lengths)
        wasted_chars = num_batches * batch_size * max_len - total_chars if max_len > 0 else 0
        char_utilization = total_chars / (num_batches * batch_size * max_len) if max_len > 0 else 0.0

        return {
            "num_texts": len(texts),
            "batch_size": batch_size,
            "num_batches": num_batches,
            "padding_waste": round(padding_waste, 3),
            "utilization": round(utilization, 3),
            "char_utilization": round(char_utilization, 3),
            "avg_batch_fill": round(len(texts) / num_batches, 2) if num_batches > 0 else 0.0
        }

    def find_optimal_batch_size(
        self,
        model_config: Dict,
        texts: List[str],
        available_memory_gb: float
    ) -> Dict[str, Union[int, float, str]]:
        """Find optimal batch size balancing throughput and memory.

        Args:
            model_config: Model configuration dict
            texts: List of texts to process
            available_memory_gb: Available GPU memory (GB)

        Returns:
            Dict with optimal batch size and reasoning
        """
        if not texts:
            return {
                "optimal_batch_size": 1,
                "reasoning": "No texts provided",
                "throughput": 0.0
            }

        # Find max feasible batch size
        mem_bench = MemoryBenchmark()
        max_batch_result = mem_bench.find_max_batch_size(model_config, available_memory_gb, 3072)

        if max_batch_result["status"] == "insufficient_memory":
            return {
                "optimal_batch_size": 0,
                "reasoning": "Insufficient memory for any batch size",
                "required_memory_gb": max_batch_result["required_memory_gb"]
            }

        max_feasible = max_batch_result["max_batch_size"]

        # Test batch sizes up to max_feasible
        test_sizes = [b for b in [1, 2, 4, 8, 16, 32, 64] if b <= max_feasible]
        if not test_sizes:
            test_sizes = [max_feasible]

        best_batch = 1
        best_score = 0.0

        for batch_size in test_sizes:
            efficiency = self.analyze_batch_efficiency(texts, batch_size)
            throughput = self.benchmark_batch_sizes(model_config, [batch_size], 3072)[0]["throughput"]

            # Score combines throughput and utilization
            score = throughput * efficiency["utilization"]

            if score > best_score:
                best_score = score
                best_batch = batch_size

        return {
            "optimal_batch_size": best_batch,
            "max_feasible_batch_size": max_feasible,
            "throughput": round(best_score, 2),
            "reasoning": f"Balances throughput and utilization for {len(texts)} texts with {available_memory_gb}GB memory"
        }

    def compare_batch_strategies(
        self,
        texts: List[str],
        strategies: List[Dict[str, Union[str, int]]]
    ) -> List[Dict[str, Union[str, int, float]]]:
        """Compare different batching strategies.

        Args:
            texts: List of texts to process
            strategies: List of strategy dicts with name and batch_size

        Returns:
            List of strategy results sorted by efficiency
        """
        if not texts or not strategies:
            return []

        results = []
        for strategy in strategies:
            name = strategy["name"]
            batch_size = strategy["batch_size"]

            efficiency = self.analyze_batch_efficiency(texts, batch_size)

            results.append({
                "name": name,
                "batch_size": batch_size,
                "num_batches": efficiency["num_batches"],
                "utilization": efficiency["utilization"],
                "padding_waste": efficiency["padding_waste"],
                "score": efficiency["utilization"] * (1.0 - efficiency["padding_waste"])
            })

        return sorted(results, key=lambda x: x["score"], reverse=True)

    def get_batch_report(
        self,
        model_config: Dict,
        texts: List[str],
        available_memory_gb: Optional[float] = None
    ) -> Dict[str, Union[str, List, Dict]]:
        """Generate comprehensive batch processing report.

        Args:
            model_config: Model configuration dict
            texts: List of texts to process
            available_memory_gb: Available memory (optional)

        Returns:
            Dict with batch analysis and recommendations
        """
        if not texts:
            return {
                "summary": "No texts provided",
                "recommendations": []
            }

        # Analyze current batch efficiency for common sizes
        strategies = [
            {"name": "small", "batch_size": 2},
            {"name": "medium", "batch_size": 4},
            {"name": "large", "batch_size": 8}
        ]

        comparison = self.compare_batch_strategies(texts, strategies)

        recommendations = []
        if available_memory_gb:
            optimal = self.find_optimal_batch_size(model_config, texts, available_memory_gb)
            recommendations.append(f"Optimal batch size: {optimal['optimal_batch_size']} (throughput: {optimal['throughput']:.2f})")
        else:
            recommendations.append("Provide available_memory_gb for optimal batch size recommendation")

        best_strategy = comparison[0] if comparison else None
        if best_strategy:
            recommendations.append(f"Best strategy: {best_strategy['name']} (batch_size={best_strategy['batch_size']}, utilization={best_strategy['utilization']:.1%})")

        return {
            "num_texts": len(texts),
            "summary": f"Analyzed {len(texts)} texts across {len(strategies)} batching strategies",
            "strategy_comparison": comparison,
            "recommendations": recommendations
        }


class BenchmarkReporter:
    """Generate comprehensive benchmark reports."""

    def __init__(self):
        self.gen_bench = GenerationBenchmark()
        self.quality_bench = QualityBenchmark()
        self.memory_bench = MemoryBenchmark()
        self.batch_bench = BatchBenchmark()

    def run_full_benchmark(
        self,
        model_config: Dict,
        texts: Optional[List[str]] = None,
        batch_sizes: Optional[List[int]] = None
    ) -> Dict[str, Union[Dict, List]]:
        """Run comprehensive benchmark suite.

        Args:
            model_config: Model configuration dict
            texts: Optional list of texts for batching analysis
            batch_sizes: Optional list of batch sizes to test

        Returns:
            Dict with all benchmark results
        """
        if texts is None:
            texts = ["Sample text " * 10] * 5  # Default test set

        if batch_sizes is None:
            batch_sizes = [1, 2, 4, 8]

        # Generation benchmarks
        gen_configs = [
            {"text_len": 100, "max_tokens": 1024, "batch_size": 1},
            {"text_len": 200, "max_tokens": 2048, "batch_size": 2},
            {"text_len": 300, "max_tokens": 3072, "batch_size": 4}
        ]
        gen_results = self.gen_bench.compare_configs(gen_configs)

        # Quality benchmarks
        quality_configs = [
            {"temperature": 0.8, "top_p": 0.9, "top_k": 100, "cfg_scale": 2.0},
            {"temperature": 1.0, "top_p": 0.95, "top_k": 250, "cfg_scale": 2.5}
        ]
        quality_results = self.quality_bench.compare_sampling_configs(quality_configs)

        # Memory benchmarks
        memory_results = self.memory_bench.benchmark_memory_usage(
            model_config,
            batch_sizes,
            [1024, 2048, 3072]
        )

        # Batch benchmarks
        batch_results = self.batch_bench.benchmark_batch_sizes(
            model_config,
            batch_sizes,
            3072
        )

        return {
            "generation": gen_results,
            "quality": quality_results,
            "memory": memory_results,
            "batch": batch_results,
            "model_config": model_config
        }

    def generate_summary(self, benchmark_results: Dict) -> Dict[str, Union[str, float, int]]:
        """Generate executive summary of benchmark results.

        Args:
            benchmark_results: Results from run_full_benchmark

        Returns:
            Dict with high-level metrics
        """
        gen_results = benchmark_results.get("generation", [])
        quality_results = benchmark_results.get("quality", [])
        memory_results = benchmark_results.get("memory", [])
        batch_results = benchmark_results.get("batch", [])

        best_rtf = min([r["rtf"] for r in gen_results]) if gen_results else None
        best_quality = max([r["quality_score"] for r in quality_results]) if quality_results else None
        min_memory = min([r["total_memory_gb"] for r in memory_results]) if memory_results else None
        max_throughput = max([r["throughput"] for r in batch_results]) if batch_results else None

        return {
            "best_rtf": round(best_rtf, 3) if best_rtf else None,
            "best_quality_score": round(best_quality, 3) if best_quality else None,
            "min_memory_gb": round(min_memory, 3) if min_memory else None,
            "max_throughput": round(max_throughput, 2) if max_throughput else None,
            "realtime_capable": best_rtf < 1.0 if best_rtf else False,
            "summary": f"RTF: {best_rtf:.2f}, Quality: {best_quality:.2f}, Min Memory: {min_memory:.1f}GB" if all([best_rtf, best_quality, min_memory]) else "Incomplete benchmark"
        }

    def generate_recommendations(
        self,
        benchmark_results: Dict,
        target: str = "balanced"
    ) -> List[Dict[str, str]]:
        """Generate recommendations based on benchmark results.

        Args:
            benchmark_results: Results from run_full_benchmark
            target: Optimization target (balanced, speed, quality, memory)

        Returns:
            List of recommendation dicts
        """
        recommendations = []

        if target == "speed":
            recommendations.append({
                "category": "generation",
                "recommendation": "Use batch_size=1 and max_tokens=1024 for lowest RTF",
                "rationale": "Minimizes generation time per sample"
            })
            recommendations.append({
                "category": "quality",
                "recommendation": "Use temperature=0.7, cfg_scale=1.5 for faster sampling",
                "rationale": "Lower values reduce sampling overhead"
            })
        elif target == "quality":
            recommendations.append({
                "category": "quality",
                "recommendation": "Use temperature=0.85, top_p=0.95, cfg_scale=2.5",
                "rationale": "Optimal balance for quality"
            })
            recommendations.append({
                "category": "generation",
                "recommendation": "Use max_tokens=3072 for full context",
                "rationale": "Longer context improves coherence"
            })
        elif target == "memory":
            recommendations.append({
                "category": "memory",
                "recommendation": "Use bfloat16 precision",
                "rationale": "Reduces memory by 50% with minimal quality loss"
            })
            recommendations.append({
                "category": "batch",
                "recommendation": "Use batch_size=1 or 2",
                "rationale": "Minimizes memory footprint"
            })
        else:  # balanced
            recommendations.append({
                "category": "generation",
                "recommendation": "Use batch_size=4, max_tokens=2048",
                "rationale": "Good balance of throughput and resource usage"
            })
            recommendations.append({
                "category": "quality",
                "recommendation": "Use temperature=0.85, cfg_scale=2.0",
                "rationale": "Standard high-quality settings"
            })
            recommendations.append({
                "category": "memory",
                "recommendation": "Use bfloat16 if available",
                "rationale": "Memory savings with negligible quality impact"
            })

        return recommendations

    def compare_models(self, model_configs: List[Dict]) -> List[Dict[str, Union[str, float]]]:
        """Compare different model configurations.

        Args:
            model_configs: List of model config dicts with optional name field

        Returns:
            List of comparison results
        """
        if not model_configs:
            return []

        results = []
        for i, config in enumerate(model_configs):
            name = config.get("name", f"model_{i}")
            params = self.memory_bench._estimate_model_params(config)

            # Estimate performance based on parameter count
            base_tokens_per_sec = 86.0
            param_factor = (1.6e9 / params) ** 0.5 if params > 0 else 1.0
            estimated_speed = base_tokens_per_sec * param_factor

            # Memory for batch_size=1, max_tokens=3072
            memory = self.memory_bench.benchmark_memory_usage(config, [1], [3072])[0]["total_memory_gb"]

            results.append({
                "name": name,
                "parameters": params,
                "estimated_tokens_per_sec": round(estimated_speed, 2),
                "memory_gb": round(memory, 3),
                "efficiency_score": round(estimated_speed / memory, 2) if memory > 0 else 0.0
            })

        return sorted(results, key=lambda x: x["efficiency_score"], reverse=True)

    def export_metrics(self, benchmark_results: Dict) -> Dict[str, Union[float, int, str]]:
        """Export flattened metrics for CSV/JSON export.

        Args:
            benchmark_results: Results from run_full_benchmark

        Returns:
            Dict with flattened metrics
        """
        summary = self.generate_summary(benchmark_results)

        gen_results = benchmark_results.get("generation", [])
        quality_results = benchmark_results.get("quality", [])
        memory_results = benchmark_results.get("memory", [])
        batch_results = benchmark_results.get("batch", [])

        metrics = {
            "rtf_min": summary.get("best_rtf"),
            "rtf_max": max([r["rtf"] for r in gen_results]) if gen_results else None,
            "quality_score_max": summary.get("best_quality_score"),
            "memory_gb_min": summary.get("min_memory_gb"),
            "memory_gb_max": max([r["total_memory_gb"] for r in memory_results]) if memory_results else None,
            "throughput_max": summary.get("max_throughput"),
            "realtime_capable": summary.get("realtime_capable"),
            "num_configs_tested": len(gen_results) + len(quality_results) + len(memory_results) + len(batch_results)
        }

        # Remove None values
        return {k: v for k, v in metrics.items() if v is not None}
