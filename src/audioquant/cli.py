"""Click CLI — compress, decompress, info, compare, benchmark, stream."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import click

from . import __version__


@click.group()
@click.version_option(__version__, prog_name="audioquant")
def main():
    """AudioQuant - AI-powered ultra-low bitrate audio codec CLI built on SNAC.

    Compress audio at 0.98-2.6 kbps with near-original quality using
    neural audio codecs. Supports WAV, MP3, FLAC, and OGG.
    """
    pass


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", default=None, help="Output .snac file path")
@click.option(
    "--model", "-m", default="snac_24khz",
    type=click.Choice(["snac_24khz", "snac_32khz", "snac_44khz"]),
    help="SNAC model (default: snac_24khz)",
)
@click.option(
    "--device", "-d", default=None,
    type=click.Choice(["cuda", "cpu", "mps"]),
    help="Device (default: auto-detect)",
)
@click.option("--no-progress", is_flag=True, help="Disable progress bar")
def compress(input_path, output, model, device, no_progress):
    """Compress an audio file to .snac format."""
    from . import audio_io, codec, format as fmt, streaming
    from .display import console, create_progress, display_compress_result, display_device_info
    from .models import AudioFile, CodecResult, MODELS

    input_path = Path(input_path)
    if output is None:
        output = input_path.with_suffix(".snac")
    else:
        output = Path(output)

    actual_device = device or codec.detect_device()
    display_device_info(actual_device)

    audio_info = audio_io.get_audio_info(input_path)
    info = MODELS[model]

    t0 = time.perf_counter()

    # Use streaming for files > 30 seconds
    if audio_info.duration_seconds > 30 and not no_progress:
        with create_progress() as progress:
            task = progress.add_task("Compressing...", total=100)

            def update_progress(frac):
                progress.update(task, completed=int(frac * 100))

            compressed = streaming.encode_streaming(
                input_path,
                model_name=model,
                device=actual_device,
                progress_callback=update_progress,
            )
    else:
        with console.status("[bold green]Compressing..."):
            audio_tensor, original_sr = audio_io.read_audio(
                input_path, target_sample_rate=info.sample_rate
            )
            compressed = codec.encode(
                audio_tensor,
                model_name=model,
                device=actual_device,
                original_sample_rate=original_sr,
                channels=audio_info.channels,
            )

    fmt.save_snac(compressed, output)
    elapsed = time.perf_counter() - t0

    result = CodecResult(
        input_file=audio_info,
        output_path=output,
        operation="compress",
        model_name=model,
        elapsed_seconds=elapsed,
        input_size_bytes=audio_info.file_size_bytes,
        output_size_bytes=output.stat().st_size,
        device=actual_device,
    )
    display_compress_result(result)


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", default=None, help="Output audio file path")
@click.option(
    "--format", "output_format", default="wav",
    type=click.Choice(["wav", "flac", "mp3", "ogg"]),
    help="Output audio format (default: wav)",
)
@click.option(
    "--device", "-d", default=None,
    type=click.Choice(["cuda", "cpu", "mps"]),
    help="Device (default: auto-detect)",
)
def decompress(input_path, output, output_format, device):
    """Decompress a .snac file back to audio."""
    from . import audio_io, codec, format as fmt
    from .display import console, display_decompress_result, display_device_info
    from .models import AudioFile, CodecResult

    input_path = Path(input_path)
    if output is None:
        output = input_path.with_suffix(f".{output_format}")
    else:
        output = Path(output)

    actual_device = device or codec.detect_device()
    display_device_info(actual_device)

    snac_info = fmt.get_snac_info(input_path)
    input_size = input_path.stat().st_size

    with console.status("[bold blue]Decompressing..."):
        t0 = time.perf_counter()
        compressed = fmt.load_snac(input_path)
        audio_tensor = codec.decode(compressed, device=actual_device)
        audio_io.write_audio(audio_tensor, output, compressed.sample_rate)
        elapsed = time.perf_counter() - t0

    # Build AudioFile for the input (snac file)
    input_file = AudioFile(
        path=input_path,
        sample_rate=snac_info["sample_rate"],
        channels=snac_info["channels"],
        num_samples=snac_info["num_samples"],
        duration_seconds=snac_info["duration_seconds"],
        format="snac",
        file_size_bytes=input_size,
    )

    result = CodecResult(
        input_file=input_file,
        output_path=output,
        operation="decompress",
        model_name=snac_info["model_name"],
        elapsed_seconds=elapsed,
        input_size_bytes=input_size,
        output_size_bytes=output.stat().st_size,
        device=actual_device,
    )
    display_decompress_result(result)


@main.command()
@click.argument("path", type=click.Path(exists=True))
def info(path):
    """Display information about an audio or .snac file."""
    from . import audio_io, format as fmt
    from .display import display_audio_info, display_snac_info

    path = Path(path)
    if path.suffix.lower() == ".snac":
        snac_info = fmt.get_snac_info(path)
        display_snac_info(snac_info)
    else:
        audio_info = audio_io.get_audio_info(path)
        display_audio_info(audio_info)


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--models", "-m", default="all",
    help="Comma-separated model names or 'all' (default: all)",
)
@click.option("--device", "-d", default=None)
@click.option("--metrics/--no-metrics", default=True, help="Compute quality metrics")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def compare(input_path, models, device, metrics, as_json):
    """Compare compression across SNAC models."""
    from . import benchmark as bench
    from .display import display_benchmark_table
    from .models import MODELS

    if models == "all":
        model_list = list(MODELS.keys())
    else:
        model_list = [m.strip() for m in models.split(",")]

    results = bench.run_benchmark(
        input_path,
        model_names=model_list,
        device=device,
        include_metrics=metrics,
    )

    if as_json:
        data = [
            {
                "model": r.model_name,
                "encode_time": r.encode_time,
                "decode_time": r.decode_time,
                "compressed_size": r.compressed_size_bytes,
                "compression_ratio": r.compression_ratio,
                "snr_db": r.snr_db,
                "pesq": r.pesq_score,
                "spectral_distance": r.spectral_distance,
            }
            for r in results
        ]
        click.echo(json.dumps(data, indent=2))
    else:
        display_benchmark_table(results)


@main.command()
@click.argument("input_paths", nargs=-1, required=True)
@click.option("--models", "-m", default="all")
@click.option("--device", "-d", default=None)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def benchmark(input_paths, models, device, as_json):
    """Benchmark models across multiple audio files."""
    from . import benchmark as bench
    from .display import console, display_benchmark_table
    from .models import MODELS

    if models == "all":
        model_list = list(MODELS.keys())
    else:
        model_list = [m.strip() for m in models.split(",")]

    all_results = bench.run_batch_benchmark(
        list(input_paths),
        model_names=model_list,
        device=device,
    )

    if as_json:
        data = {}
        for filename, results in all_results.items():
            data[filename] = [
                {
                    "model": r.model_name,
                    "encode_time": r.encode_time,
                    "decode_time": r.decode_time,
                    "compressed_size": r.compressed_size_bytes,
                    "compression_ratio": r.compression_ratio,
                    "snr_db": r.snr_db,
                }
                for r in results
            ]
        click.echo(json.dumps(data, indent=2))
    else:
        for filename, results in all_results.items():
            console.print(f"\n[bold]File: {filename}[/bold]")
            display_benchmark_table(results)


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", required=True, help="Output .snac file path")
@click.option("--model", "-m", default="snac_24khz",
              type=click.Choice(["snac_24khz", "snac_32khz", "snac_44khz"]))
@click.option("--chunk-duration", default=1.0, type=float, help="Chunk duration in seconds")
@click.option("--device", "-d", default=None)
def stream(input_path, output, model, chunk_duration, device):
    """Encode a large audio file using streaming (chunked) mode."""
    from . import format as fmt, streaming
    from .display import console, create_progress, display_compress_result, display_device_info
    from . import audio_io, codec
    from .models import CodecResult, StreamConfig

    input_path = Path(input_path)
    output = Path(output)

    actual_device = device or codec.detect_device()
    display_device_info(actual_device)

    audio_info = audio_io.get_audio_info(input_path)

    config = StreamConfig(
        model_name=model,
        chunk_duration_seconds=chunk_duration,
        device=actual_device,
    )

    t0 = time.perf_counter()
    with create_progress() as progress:
        task = progress.add_task("Streaming encode...", total=100)

        def update_progress(frac):
            progress.update(task, completed=int(frac * 100))

        compressed = streaming.encode_streaming(
            input_path,
            model_name=model,
            config=config,
            device=actual_device,
            progress_callback=update_progress,
        )

    fmt.save_snac(compressed, output)
    elapsed = time.perf_counter() - t0

    result = CodecResult(
        input_file=audio_info,
        output_path=output,
        operation="compress",
        model_name=model,
        elapsed_seconds=elapsed,
        input_size_bytes=audio_info.file_size_bytes,
        output_size_bytes=output.stat().st_size,
        device=actual_device,
    )
    display_compress_result(result)


if __name__ == "__main__":
    main()
