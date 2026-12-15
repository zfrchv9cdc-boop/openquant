use std::fs;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

use openquant_rs::checkpoint::{
    inspect_checkpoint, pack_checkpoint, unpack_checkpoint, CheckpointInspection, PackOptions,
};
use openquant_rs::checkpoint_info::{inspect_int8_checkpoint, render_text as render_int8_text};
use openquant_rs::model::{analyze_model, inspect_model, render_analysis_text, AnalyzeOptions};
use openquant_rs::report::{benchmark_text, make_cpu_report, render_report_summary};
use openquant_rs::util::absolute_path;
use openquant_rs::Result;

#[derive(Parser, Debug)]
#[command(
    name = "openquant",
    version,
    about = "OpenQuant AI optimization toolkit (native Rust)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Pack a SafeTensors checkpoint into OpenQuant's groupwise INT4 format
    Pack(PackArgs),
    /// Restore a packed INT4 checkpoint to SafeTensors
    Unpack(UnpackArgs),
    /// Inspect and validate a packed INT4 checkpoint
    Inspect(InspectArgs),
    /// Inspect and verify a portable INT8 checkpoint
    CheckpointInfo(CheckpointInfoArgs),
    /// Inspect pretrained SafeTensors weights
    InspectModel(InspectModelArgs),
    /// Compare INT8, INT4, and groupwise INT4 on pretrained weights
    AnalyzeModel(AnalyzeModelArgs),
    /// Benchmark symmetric INT8 and INT4 on synthetic weights
    Cpu(CpuArgs),
    /// Save a reproducible CPU quantization report
    Report(ReportArgs),
}

#[derive(Args, Debug)]
struct PackArgs {
    /// Input FP16/FP32 SafeTensors checkpoint
    #[arg(long)]
    input: PathBuf,
    /// New output .safetensors path (a .json manifest is written beside it)
    #[arg(long)]
    output: PathBuf,
    /// Even group size >= 2 for groupwise INT4 quantization
    #[arg(long, default_value_t = 32)]
    group_size: usize,
    /// Minimum number of elements before a 2D float matrix is quantized
    #[arg(long, default_value_t = 4096)]
    min_elements: usize,
    /// Keep this eligible matrix raw; repeat for multiple tensors
    #[arg(long = "keep-raw", value_name = "TENSOR")]
    keep_raw: Vec<String>,
}

#[derive(Args, Debug)]
struct UnpackArgs {
    /// Packed INT4 checkpoint (.safetensors with its .json manifest)
    #[arg(long)]
    input: PathBuf,
    /// New output .safetensors path
    #[arg(long)]
    output: PathBuf,
}

#[derive(Args, Debug)]
struct InspectArgs {
    /// Packed INT4 checkpoint (.safetensors with its .json manifest)
    #[arg(long)]
    input: PathBuf,
    /// Print structured JSON instead of the text summary
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct CheckpointInfoArgs {
    /// Portable INT8 checkpoint (.safetensors with its .json manifest)
    #[arg(long)]
    input: PathBuf,
    /// Print structured JSON instead of the text summary
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct InspectModelArgs {
    /// SafeTensors model checkpoint
    #[arg(long)]
    input: PathBuf,
    /// Maximum number of eligible layers to print
    #[arg(long, default_value_t = 12)]
    limit: usize,
    /// Case-insensitive substring filter on tensor names
    #[arg(long, default_value = "")]
    contains: String,
}

#[derive(Args, Debug)]
struct AnalyzeModelArgs {
    /// SafeTensors model checkpoint
    #[arg(long)]
    input: PathBuf,
    /// Maximum number of eligible layers to analyze
    #[arg(long, default_value_t = 6)]
    max_layers: usize,
    /// Number of synthetic activation rows per layer
    #[arg(long, default_value_t = 8)]
    batch_size: usize,
    /// Even group size >= 2 for groupwise INT4
    #[arg(long, default_value_t = 32)]
    group_size: usize,
    /// Seed for synthetic activations
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Case-insensitive substring filter on tensor names
    #[arg(long, default_value = "")]
    contains: String,
    /// JSON report destination
    #[arg(long, default_value = "reports/real_model_v06.json")]
    output: PathBuf,
}

#[derive(Args, Debug)]
struct CpuArgs {
    /// Number of weight rows
    #[arg(long, default_value_t = 1024)]
    rows: usize,
    /// Number of weight columns
    #[arg(long, default_value_t = 1024)]
    cols: usize,
}

#[derive(Args, Debug)]
struct ReportArgs {
    /// Number of weight rows
    #[arg(long, default_value_t = 1024)]
    rows: usize,
    /// Number of weight columns
    #[arg(long, default_value_t = 1024)]
    cols: usize,
    /// Seed for synthetic normal weights
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Even group size >= 2 for groupwise INT4
    #[arg(long, default_value_t = 32)]
    group_size: usize,
    /// JSON report destination
    #[arg(long, default_value = "reports/openquant_cpu.json")]
    output: PathBuf,
}

fn render_int4_inspection(info: &CheckpointInspection) -> String {
    let mut output = String::new();
    output.push_str("OPENQUANT INT4 CHECKPOINT\n");
    output.push_str("------------------------------------------------\n");
    output.push_str(&format!("Format: {}\n", info.format));
    output.push_str(&format!(
        "Source: {} ({} bytes)\n",
        info.source_filename, info.source_bytes
    ));
    output.push_str(&format!("Source SHA-256: {}\n", info.source_sha256));
    output.push_str(&format!(
        "Archive: {} bytes, {} tensors\n",
        info.archive_bytes, info.archive_tensors
    ));
    output.push_str(&format!(
        "Quantized tensors: {} / {}\n",
        info.quantized_count, info.total_tensors
    ));
    output.push_str(&format!(
        "Backend: {}\n",
        info.quantization_backend.as_deref().unwrap_or("unrecorded")
    ));
    if !info.preserved_raw_names.is_empty() {
        output.push_str(&format!(
            "Preserved raw weights: {}\n",
            info.preserved_raw_names.join(", ")
        ));
    }
    output
}

fn write_json_report<T: serde::Serialize>(path: &PathBuf, value: &T) -> Result<PathBuf> {
    let absolute = absolute_path(path)?;
    if let Some(parent) = absolute.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut text = serde_json::to_string_pretty(value)?;
    text.push('\n');
    fs::write(&absolute, text)?;
    Ok(absolute)
}

fn dispatch(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Pack(args) => {
            let options = PackOptions {
                group_size: args.group_size,
                min_elements: args.min_elements,
                keep_raw_names: args.keep_raw,
            };
            let stats = pack_checkpoint(&args.input, &args.output, &options)?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
        Commands::Unpack(args) => {
            let stats = unpack_checkpoint(&args.input, &args.output)?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
        Commands::Inspect(args) => {
            let info = inspect_checkpoint(&args.input)?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&info)?);
            } else {
                print!("{}", render_int4_inspection(&info));
            }
        }
        Commands::CheckpointInfo(args) => {
            let info = inspect_int8_checkpoint(&args.input)?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&info)?);
            } else {
                print!("{}", render_int8_text(&info));
            }
        }
        Commands::InspectModel(args) => {
            let info = inspect_model(&args.input, args.limit, &args.contains)?;
            println!("Checkpoint tensors: {}", info.total_tensors);
            println!("Eligible matrices: {}", info.eligible_matrices);
            for layer in &info.layers {
                let shape = layer
                    .shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                println!("{} [{}] {}", layer.name, shape, layer.dtype);
            }
        }
        Commands::AnalyzeModel(args) => {
            let options = AnalyzeOptions {
                max_layers: args.max_layers,
                batch_size: args.batch_size,
                group_size: args.group_size,
                seed: args.seed,
                contains: args.contains,
            };
            let report = analyze_model(&args.input, &options)?;
            let saved = write_json_report(&args.output, &report)?;
            print!("{}", render_analysis_text(&report));
            println!("\nReport saved: {}", saved.display());
        }
        Commands::Cpu(args) => {
            print!("{}", benchmark_text(args.rows, args.cols)?);
        }
        Commands::Report(args) => {
            let report = make_cpu_report(args.rows, args.cols, args.seed, args.group_size)?;
            let saved = write_json_report(&args.output, &report)?;
            println!("Report saved: {}", saved.display());
            print!("{}", render_report_summary(&report));
        }
    }
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    if let Err(error) = dispatch(cli) {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
