"""Rich terminal output — progress bars, tables, result panels."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from .models import AudioFile, BenchmarkResult, CodecResult, MODELS

console = Console()


def display_compress_result(result: CodecResult) -> None:
    """Display compression result in a styled panel."""
    ratio = result.compression_ratio
    speed = result.speed_realtime

    lines = [
        f"[bold]Input:[/bold]  {result.input_file.path.name}  "
        f"({_fmt_size(result.input_size_bytes)})",
        f"[bold]Output:[/bold] {result.output_path.name}  "
        f"({_fmt_size(result.output_size_bytes)})",
        f"[bold]Model:[/bold]  {result.model_name}",
        f"[bold]Ratio:[/bold]  [green]{ratio:.0f}:1[/green]",
        f"[bold]Time:[/bold]   {result.elapsed_seconds:.2f}s  "
        f"([cyan]{speed:.1f}x realtime[/cyan])",
        f"[bold]Device:[/bold] {result.device}",
    ]
    panel = Panel(
        "\n".join(lines),
        title="[bold green]Compression Complete[/bold green]",
        border_style="green",
    )
    console.print(panel)


def display_decompress_result(result: CodecResult) -> None:
    """Display decompression result in a styled panel."""
    speed = result.speed_realtime

    lines = [
        f"[bold]Input:[/bold]  {result.input_file.path.name}  "
        f"({_fmt_size(result.input_size_bytes)})",
        f"[bold]Output:[/bold] {result.output_path.name}  "
        f"({_fmt_size(result.output_size_bytes)})",
        f"[bold]Model:[/bold]  {result.model_name}",
        f"[bold]Time:[/bold]   {result.elapsed_seconds:.2f}s  "
        f"([cyan]{speed:.1f}x realtime[/cyan])",
        f"[bold]Device:[/bold] {result.device}",
    ]
    panel = Panel(
        "\n".join(lines),
        title="[bold blue]Decompression Complete[/bold blue]",
        border_style="blue",
    )
    console.print(panel)


def display_audio_info(info: AudioFile) -> None:
    """Display audio file metadata in a table."""
    table = Table(title=f"Audio Info: {info.path.name}", show_header=False)
    table.add_column("Property", style="bold")
    table.add_column("Value")

    table.add_row("Path", str(info.path))
    table.add_row("Format", info.format.upper())
    table.add_row("Sample Rate", f"{info.sample_rate:,} Hz")
    table.add_row("Channels", f"{info.channels} ({'stereo' if info.is_stereo else 'mono'})")
    table.add_row("Duration", _fmt_duration(info.duration_seconds))
    if info.bit_depth:
        table.add_row("Bit Depth", f"{info.bit_depth}-bit")
    table.add_row("File Size", _fmt_size(info.file_size_bytes))
    if info.bitrate_kbps > 0:
        table.add_row("Bitrate", f"{info.bitrate_kbps:.1f} kbps")

    console.print(table)


def display_snac_info(info: Dict[str, Any], file_size: Optional[int] = None) -> None:
    """Display .snac file header information."""
    table = Table(title="SNAC File Info", show_header=False)
    table.add_column("Property", style="bold")
    table.add_column("Value")

    table.add_row("Model", info.get("model_name", "?"))
    table.add_row("Format Version", str(info.get("version", "?")))
    table.add_row("Sample Rate", f"{info.get('sample_rate', 0):,} Hz")
    table.add_row("Original Rate", f"{info.get('original_sample_rate', 0):,} Hz")
    table.add_row("Channels", str(info.get("channels", "?")))
    table.add_row("Duration", _fmt_duration(info.get("duration_seconds", 0)))
    table.add_row("RVQ Levels", str(info.get("num_rvq_levels", "?")))

    token_counts = info.get("token_counts", [])
    if token_counts:
        for i, count in enumerate(token_counts):
            table.add_row(f"  Level {i} Tokens", f"{count:,}")
        table.add_row("Total Tokens", f"{info.get('total_tokens', 0):,}")

    sz = file_size if file_size is not None else info.get("file_size_bytes", 0)
    if sz:
        table.add_row("File Size", _fmt_size(sz))

    console.print(table)


def display_benchmark_table(results: List[BenchmarkResult]) -> None:
    """Display benchmark results in a comparison table."""
    table = Table(title="Benchmark Results")
    table.add_column("Model", style="bold")
    table.add_column("Rate", justify="right")
    table.add_column("Bitrate", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("Ratio", justify="right")
    table.add_column("Encode", justify="right")
    table.add_column("Decode", justify="right")
    table.add_column("SNR (dB)", justify="right")
    table.add_column("Spectral", justify="right")
    table.add_column("PESQ", justify="right")

    for r in results:
        model_info = MODELS.get(r.model_name)
        rate = f"{model_info.sample_rate // 1000}kHz" if model_info else "?"
        bitrate = f"{model_info.bitrate_kbps:.1f}k" if model_info else "?"

        table.add_row(
            r.model_name,
            rate,
            bitrate,
            _fmt_size(r.compressed_size_bytes),
            f"[green]{r.compression_ratio:.0f}:1[/green]",
            f"{r.encode_time:.2f}s",
            f"{r.decode_time:.2f}s",
            f"{r.snr_db:.1f}" if r.snr_db is not None else "-",
            f"{r.spectral_distance:.3f}" if r.spectral_distance is not None else "-",
            f"{r.pesq_score:.2f}" if r.pesq_score is not None else "-",
        )

    console.print(table)


def display_device_info(device: str) -> None:
    """Display which device is being used."""
    if device == "cuda":
        import torch
        gpu_name = torch.cuda.get_device_name(0)
        console.print(f"[bold]Device:[/bold] CUDA ({gpu_name})")
    elif device == "mps":
        console.print("[bold]Device:[/bold] MPS (Apple Silicon)")
    else:
        console.print("[bold]Device:[/bold] CPU")


def create_progress() -> Progress:
    """Create a configured Rich progress bar."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeRemainingColumn(),
        console=console,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fmt_size(size_bytes: int) -> str:
    """Format bytes as human-readable size."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


def _fmt_duration(seconds: float) -> str:
    """Format seconds as mm:ss or hh:mm:ss."""
    if seconds < 0:
        return "0:00"
    total_secs = int(seconds)
    hours = total_secs // 3600
    minutes = (total_secs % 3600) // 60
    secs = total_secs % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
