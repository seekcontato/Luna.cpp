#!/usr/bin/env python3
"""Coleta benchmark comparativo CPU/Vulkan para luna-lite 1.6.2.

O teste de inferência usa o mesmo modelo/dispositivo em ambos os modos. O
matmul sintético `luna gpu bench` é mantido como validação do caminho Vulkan,
não como substituto do throughput de inferência.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "Explique em uma frase o que e recursao em programacao."
BENCH_RE = re.compile(
    r"threads=(\d+)\s+prefill\(1x1\)\s+([0-9]+(?:\.[0-9]+)?)\s+tok/s\s+"
    r"prefill\(lote\)\s+([0-9]+(?:\.[0-9]+)?)\s+tok/s\s+"
    r"decode\s+([0-9]+(?:\.[0-9]+)?)\s+tok/s"
)
GPU_DEVICE_RE = re.compile(r"^dispositivo\s*:\s*(.+)$", re.MULTILINE)
GPU_DRIVER_RE = re.compile(r"^driver\s*:\s*(.+)$", re.MULTILINE)
VULKAN_PREFILL_RE = re.compile(
    r"^vulkan_prefill:\s*matmuls=(\d+)\s+submits=(\d+)\s+dispatches=(\d+)\s+"
    r"kernel_us=(\d+)\s+host_submit_wait_us=(\d+)$",
    re.MULTILINE,
)
SOFTWARE_MARKERS = (
    "llvmpipe",
    "lavapipe",
    "swiftshader",
    "softpipe",
    "nullhw",
    "software rasterizer",
)
HARDWARE_MARKERS = (
    "mali",
    "adreno",
    "powervr",
    "vivante",
    "geforce",
    "nvidia",
    "radeon",
    "intel",
    "apple",
    "xclipse",
)


class BenchmarkError(RuntimeError):
    pass


def run_command(command: List[str], env: Optional[dict] = None, cwd: Optional[Path] = None) -> str:
    try:
        result = subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise BenchmarkError("Não foi possível executar {}: {}".format(command[0], exc))
    output = result.stdout.strip()
    if result.returncode != 0:
        raise BenchmarkError(
            "Comando terminou com código {}: {}\n{}".format(
                result.returncode, " ".join(command), output
            )
        )
    return output


def resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def read_os_release() -> str:
    path = Path("/etc/os-release")
    if not path.is_file():
        return ""
    values: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key] = value.strip().strip('"')
    return "{} {}".format(values.get("NAME", ""), values.get("VERSION", "")).strip()


def read_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith(("model name", "hardware", "processor name")) and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or "não identificado"


def read_total_ram() -> str:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                try:
                    kb = int(line.split()[1])
                    return "{:.2f} GiB".format(kb / (1024 * 1024))
                except (IndexError, ValueError):
                    break
    return "não identificado"


def optional_command(command: List[str]) -> str:
    if not shutil.which(command[0]):
        return ""
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
            errors="replace",
            check=False,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def device_metadata(gpu_report: str) -> Tuple[str, str, str, bool, str, bool]:
    available = bool(re.search(r"^disponivel\s*:\s*sim\s*$", gpu_report, re.MULTILINE))
    device_match = GPU_DEVICE_RE.search(gpu_report)
    driver_match = GPU_DRIVER_RE.search(gpu_report)
    device = device_match.group(1).strip() if device_match else "não identificado"
    driver = driver_match.group(1).strip() if driver_match else "não identificado"
    probe_text = (device + " " + driver).lower()
    device_type = "não informado"
    vulkaninfo = optional_command(["vulkaninfo", "--summary"])
    if vulkaninfo:
        blocks = re.split(r"(?=GPU\d+:)", vulkaninfo)
        matching = next((block for block in blocks if device.lower() in block.lower()), "")
        type_match = re.search(r"deviceType\s*=\s*PHYSICAL_DEVICE_TYPE_(\w+)", matching)
        if type_match:
            device_type = type_match.group(1)
    software = any(marker in probe_text for marker in SOFTWARE_MARKERS) or device_type in ("CPU", "VIRTUAL_GPU")
    physical = device_type in ("INTEGRATED_GPU", "DISCRETE_GPU") or any(
        marker in probe_text for marker in HARDWARE_MARKERS
    )
    return device, driver, "sim" if available else "não", software, device_type, physical


def build_cache(binary: Path) -> Dict[str, str]:
    candidates = [binary.parent] + list(binary.parents)
    cache = None
    for parent in candidates:
        candidate = parent / "CMakeCache.txt"
        if candidate.is_file():
            cache = candidate
            break
    if not cache:
        return {}
    result: Dict[str, str] = {}
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("//") or line.startswith("#") or "=" not in line or ":" not in line:
            continue
        left, value = line.split("=", 1)
        key = left.rsplit(":", 1)[0]
        if key in ("CMAKE_BUILD_TYPE", "LUNA_VULKAN", "LUNA_NATIVE", "CMAKE_CXX_COMPILER"):
            result[key] = value
    return result


def source_revision(value: str) -> str:
    if value:
        return value
    try:
        return run_command(["git", "rev-parse", "HEAD"], cwd=ROOT)
    except BenchmarkError:
        return "não identificado; informe com --source-revision"


def parse_bench(output: str) -> Dict[str, float]:
    match = BENCH_RE.search(output)
    if not match:
        raise BenchmarkError("A saída de `luna bench` não contém as métricas esperadas:\n" + output)
    gpu_stats = VULKAN_PREFILL_RE.search(output)
    if not gpu_stats:
        raise BenchmarkError(
            "O binário não reportou contadores do prefill Vulkan. Aplique "
            "tools/benchmark_vulkan_1.6.2_diagnostics.patch na revisão 1.6.2 e recompile.\n" + output
        )
    return {
        "threads": int(match.group(1)),
        "prefill_1x1": float(match.group(2)),
        "prefill_batch": float(match.group(3)),
        "decode": float(match.group(4)),
        "gpu_matmuls": int(gpu_stats.group(1)),
        "gpu_submits": int(gpu_stats.group(2)),
        "gpu_dispatches": int(gpu_stats.group(3)),
        "gpu_kernel_us": int(gpu_stats.group(4)),
        "gpu_host_us": int(gpu_stats.group(5)),
    }


def percentile_summary(values: List[float]) -> str:
    if not values:
        return "—"
    return "mediana {:.2f}; min–máx {:.2f}–{:.2f} tok/s".format(
        statistics.median(values), min(values), max(values)
    )


def fmt_float(value: float) -> str:
    return "{:.2f}".format(value)


def environment_report() -> Dict[str, str]:
    android_release = optional_command(["getprop", "ro.build.version.release"])
    android_model = optional_command(["getprop", "ro.product.model"])
    battery = optional_command(["termux-battery-status"])
    if battery:
        try:
            import json

            battery_obj = json.loads(battery)
            battery = "{}% ({})".format(
                battery_obj.get("percentage", "?"), battery_obj.get("status", "status desconhecido")
            )
        except (ValueError, TypeError):
            battery = battery.replace("\n", " ")[:160]
    thermal = optional_command(["dumpsys", "thermalservice"])
    if thermal:
        thermal = " ".join(thermal.split())[:240]
    governors = sorted(
        {
            p.read_text(encoding="utf-8", errors="replace").strip()
            for p in Path("/sys/devices/system/cpu").glob("cpu*/cpufreq/scaling_governor")
            if p.is_file()
        }
    )
    return {
        "data/hora local": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "sistema": read_os_release() or platform.platform(),
        "kernel": platform.release(),
        "arquitetura": platform.machine(),
        "dispositivo Android": android_model or "não identificado/não Android",
        "versão Android": android_release or "—",
        "CPU": read_cpu_model(),
        "núcleos lógicos": str(os.cpu_count() or "não identificado"),
        "RAM total": read_total_ram(),
        "governor de CPU": ", ".join(governors) if governors else "não disponível",
        "bateria": battery or "não disponível",
        "estado térmico Android": thermal or "não disponível",
    }


def run_bench(binary: Path, model: Path, base_env: dict, mode: str) -> Tuple[Dict[str, float], str]:
    env = base_env.copy()
    env["LUNA_GPU"] = "1" if mode == "vulkan" else "0"
    output = run_command([str(binary), "bench", str(model)], env=env, cwd=ROOT)
    values = parse_bench(output)
    if mode == "vulkan" and values["gpu_submits"] == 0:
        raise BenchmarkError(
            "O prefill do modelo não enviou trabalho à GPU Vulkan (0 submits). "
            "Este modelo/configuração não produz uma medição válida de inferência Vulkan; "
            "use um modelo suportado maior, como Qwen2.5-0.5B Q4_K_M, e repita.\n" + output
        )
    if mode == "cpu" and values["gpu_submits"] != 0:
        raise BenchmarkError("O modo CPU inesperadamente enviou trabalho Vulkan:\n" + output)
    return values, output


def run(args: argparse.Namespace) -> Path:
    binary = resolve_path(args.binary, ROOT)
    model = resolve_path(args.model, Path.cwd())
    if not binary.is_file() or not os.access(str(binary), os.X_OK):
        raise BenchmarkError("Executável não encontrado ou sem permissão de execução: {}".format(binary))
    if not model.is_file():
        raise BenchmarkError("Arquivo GGUF não encontrado; passe o caminho completo com --model: {}".format(model))
    if args.repeats < 1 or args.warmups < 0:
        raise BenchmarkError("--repeats deve ser >= 1 e --warmups deve ser >= 0")
    if args.threads is not None and args.threads < 1:
        raise BenchmarkError("--threads deve ser >= 1")
    if args.min_macs < 1:
        raise BenchmarkError("--min-macs deve ser >= 1")
    if args.batch < 1:
        raise BenchmarkError("--batch deve ser >= 1")

    version = run_command([str(binary), "--version"], cwd=ROOT)
    if args.expected_version.lower() != "any" and args.expected_version not in version:
        raise BenchmarkError(
            "Versão incompatível: esperado {!r}, executável informou {!r}. "
            "Use o binário 1.6.2 ou passe --expected-version any conscientemente.".format(
                args.expected_version, version
            )
        )

    env = os.environ.copy()
    env.update(
        {
            "LUNA_GPU_MIN_MACS": str(args.min_macs),
            "LUNA_GPU_GEMV": "0",
            "LUNA_GPU_PREFILL": "1",
            "LUNA_GPU_F16_X": "1",
            "LUNA_GPU_CACHE": "1",
            "LUNA_BATCH": str(args.batch),
        }
    )
    if args.threads is not None:
        env["LUNA_THREADS"] = str(args.threads)

    gpu_env = env.copy()
    gpu_env["LUNA_GPU"] = "1"
    report = run_command([str(binary), "gpu"], env=gpu_env, cwd=ROOT)
    device, driver, available, is_software, device_type, physical_known = device_metadata(report)
    if available != "sim":
        raise BenchmarkError("O binário não encontrou um dispositivo Vulkan de compute:\n" + report)
    if is_software and not args.allow_software:
        raise BenchmarkError(
            "O dispositivo encontrado é um renderizador Vulkan por software ({}; {}). "
            "Ele não conta como GPU física; execute em hardware real. Para testar apenas o coletor, "
            "use --allow-software (o relatório ficará marcado como software).".format(device, driver)
        )
    if not is_software and not physical_known and not args.assume_physical and not args.allow_software:
        raise BenchmarkError(
            "A sonda Vulkan não confirmou o tipo/nome de uma GPU física (dispositivo: {}; tipo: {}). "
            "Confira `luna gpu`/`vulkaninfo`; se o hardware for real, informe --assume-physical.".format(
                device, device_type
            )
        )

    synthetic = run_command([str(binary), "gpu", "bench"], env=gpu_env, cwd=ROOT)
    f32_gpu = re.search(r"^F32\s*:\s*GPU\s+[0-9.]+\s+GFLOP/s", synthetic, re.MULTILINE)
    q4_gpu = re.search(r"^Q4_K\s*:\s*GPU\s+[0-9.]+\s+GFLOP/s", synthetic, re.MULTILINE)
    if not f32_gpu or not q4_gpu:
        raise BenchmarkError(
            "A sonda encontrou um dispositivo, mas `luna gpu bench` não confirmou F32 e Q4_K na GPU:\n"
            + synthetic
        )

    # Aquecimento em cada modo antes da coleta. A ordem das medições alterna
    # entre as repetições para reduzir viés por aquecimento/throttling.
    warmup_outputs: List[Tuple[str, int, str]] = []
    for mode in ("cpu", "vulkan"):
        for index in range(args.warmups):
            _, output = run_bench(binary, model, env, mode)
            warmup_outputs.append((mode, index + 1, output))

    samples: Dict[str, List[Dict[str, float]]] = {"cpu": [], "vulkan": []}
    raw_samples: List[Tuple[str, int, str]] = []
    for index in range(args.repeats):
        order = ("vulkan", "cpu") if index % 2 == 0 else ("cpu", "vulkan")
        for mode in order:
            values, output = run_bench(binary, model, env, mode)
            samples[mode].append(values)
            raw_samples.append((mode, index + 1, output))

    out_path = Path(args.report).expanduser() if args.report else ROOT / "benchmark-results" / (
        "vulkan-{}.md".format(dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    )
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    host = environment_report()
    cache = build_cache(binary)
    revision = source_revision(args.source_revision)
    if is_software:
        gpu_kind = "renderizador por software; não conta como GPU física"
    elif physical_known:
        gpu_kind = "GPU física identificada"
    else:
        gpu_kind = "GPU física confirmada manualmente pelo operador"
    lines = [
        "# Benchmark Vulkan — luna-lite",
        "",
        "- **Data da coleta:** {}".format(host["data/hora local"]),
        "- **Resultado:** {}".format("diagnóstico de software; não é evidência de GPU física" if is_software else "dispositivo não identificado como software"),
        "- **Versão do executável:** `{}`".format(version),
        "- **Revisão-fonte informada:** `{}`".format(revision),
        "- **Modelo:** `{}` ({:.2f} GiB)".format(model.name, model.stat().st_size / (1024 ** 3)),
        "- **GPU Vulkan:** {} — {}; tipo Vulkan: {}; driver/API: {}".format(gpu_kind, device, device_type, driver),
        "",
        "## Resultado principal",
        "",
        "| Métrica de `luna bench` | CPU (`LUNA_GPU=0`) | Vulkan (`LUNA_GPU=1`) |",
        "|---|---:|---:|",
    ]
    metric_labels = (
        ("prefill 1x1", "prefill_1x1"),
        ("prefill em lote", "prefill_batch"),
        ("decode", "decode"),
    )
    for label, key in metric_labels:
        lines.append(
            "| {} | {} | {} |".format(
                label,
                percentile_summary([sample[key] for sample in samples["cpu"]]),
                percentile_summary([sample[key] for sample in samples["vulkan"]]),
            )
        )
    thread_values = sorted(
        {int(sample["threads"]) for mode_samples in samples.values() for sample in mode_samples}
    )
    lines.extend(
        [
            "",
            "Cada amostra Vulkan só é aceita depois de confirmar submits no prefill em lote; CPU deve registrar zero submits. O `luna bench` da 1.6.2 mede prefill 1x1, prefill em lote e decode; por política, GEMV/decode fica na CPU por padrão (`LUNA_GPU_GEMV=0`). O teste sintético abaixo confirma os shaders, mas não substitui a medição de inferência.",
            "",
            "## Condições e configuração",
            "",
            "| Campo | Valor |",
            "|---|---|",
        ]
    )
    for key, value in host.items():
        lines.append("| {} | {} |".format(key, str(value).replace("|", "\\|").replace("\n", " ")))
    lines.extend(
        [
            "| dispositivo Vulkan | {} |".format(device.replace("|", "\\|")),
            "| tipo do dispositivo (vulkaninfo, se disponível) | `{}` |".format(device_type),
            "| driver / API Vulkan | {} |".format(driver.replace("|", "\\|")),
            "| suporte Vulkan no build | `{}` |".format(cache.get("LUNA_VULKAN", "não encontrado no CMakeCache")),
            "| tipo de build | `{}` |".format(cache.get("CMAKE_BUILD_TYPE", "não encontrado no CMakeCache")),
            "| LUNA_NATIVE | `{}` |".format(cache.get("LUNA_NATIVE", "não encontrado no CMakeCache")),
            "| compilador C++ | `{}` |".format(cache.get("CMAKE_CXX_COMPILER", "não encontrado no CMakeCache")),
            "| threads observadas | `{}` |".format(", ".join(map(str, thread_values))),
            "| aquecimento | {} execução(ões) por modo |".format(args.warmups),
            "| medições | {} execução(ões) por modo; ordem alternada |".format(args.repeats),
            "| política de offload | `LUNA_GPU_MIN_MACS={}`, `LUNA_GPU_GEMV=0`, `LUNA_GPU_PREFILL=1`, `LUNA_GPU_F16_X=1`, `LUNA_GPU_CACHE=1`, `LUNA_BATCH={}` |".format(args.min_macs, args.batch),
            "| caminho do prompt | `{}` |".format(PROMPT),
            "| observações do operador | {} |".format(args.notes.replace("|", "\\|").replace("\n", " ") or "—"),
            "",
            "## Validação sintética Vulkan (não é throughput de inferência)",
            "",
            "```text",
            synthetic,
            "```",
            "",
            "## Execuções individuais",
            "",
            "Threads observadas: `{}`. Valores em tok/s; resumo usa mediana e faixa min–máx de {} execuções por modo.".format(
                ", ".join(map(str, thread_values)), args.repeats
            ),
            "",
            "| Modo | Execução | Threads | Prefill 1x1 | Prefill em lote | Decode | Submits Vulkan no prefill | Kernel GPU (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode in ("cpu", "vulkan"):
        for index, sample in enumerate(samples[mode], 1):
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    "CPU" if mode == "cpu" else "Vulkan",
                    index,
                    int(sample["threads"]),
                    fmt_float(sample["prefill_1x1"]),
                    fmt_float(sample["prefill_batch"]),
                    fmt_float(sample["decode"]),
                    int(sample["gpu_submits"]),
                    fmt_float(sample["gpu_kernel_us"] / 1000.0),
                )
            )
    lines.extend(["", "## Saídas brutas", ""])
    for mode, index, output in warmup_outputs:
        lines.extend(
            [
                "### Aquecimento {} — {} {}".format("CPU" if mode == "cpu" else "Vulkan", index, ""),
                "",
                "```text",
                output,
                "```",
                "",
            ]
        )
    for mode, index, output in raw_samples:
        lines.extend(
            [
                "### Medição {} — repetição {}".format("CPU" if mode == "cpu" else "Vulkan", index),
                "",
                "```text",
                output,
                "```",
                "",
            ]
        )
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_path


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compara inferência CPU/Vulkan na mesma máquina e salva um relatório Markdown reproduzível."
    )
    parser.add_argument("--binary", default=str(ROOT / "build-vulkan" / "luna"), help="caminho do executável luna")
    parser.add_argument("--model", required=True, help="caminho completo para um arquivo GGUF")
    parser.add_argument("--expected-version", default="1.6.2", help="versão obrigatória do executável; use 'any' para desativar a checagem")
    parser.add_argument("--source-revision", default="", help="SHA da revisão que gerou o binário (padrão: HEAD do checkout do script)")
    parser.add_argument("--warmups", type=int, default=1, help="aquecimentos por modo (padrão: 1)")
    parser.add_argument("--repeats", type=int, default=5, help="medições por modo (padrão: 5)")
    parser.add_argument("--threads", type=int, help="fixa LUNA_THREADS igualmente nos dois modos")
    parser.add_argument("--min-macs", type=int, default=8 * 1024 * 1024, help="limiar LUNA_GPU_MIN_MACS (padrão: 8 Mi MACs)")
    parser.add_argument("--batch", type=int, default=32, help="LUNA_BATCH (padrão: 32)")
    parser.add_argument("--report", help="arquivo Markdown de saída (padrão: benchmark-results/vulkan-<data>.md)")
    parser.add_argument("--notes", default="", help="condições observadas pelo operador, por exemplo temperatura ambiente")
    parser.add_argument(
        "--allow-software",
        action="store_true",
        help="permite renderizadores conhecidos como software para testar o coletor; não conta como benchmark em GPU física",
    )
    parser.add_argument(
        "--assume-physical",
        action="store_true",
        help="confirma manualmente como física uma GPU cujo tipo/nome não foi reconhecido",
    )
    return parser


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    try:
        report = run(args)
    except BenchmarkError as exc:
        print("ERRO: {}".format(exc), file=sys.stderr)
        return 2
    print("Relatório salvo em: {}".format(report))
    if args.allow_software:
        print("Aviso: --allow-software foi usado; estes resultados não comprovam desempenho em GPU física.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
