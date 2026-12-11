"""Assemble the existing DSP modules under isolated names for the SDK sample."""

from pathlib import Path
import re
import sys


work = Path(__file__).resolve().parents[1] / "examples/rk2118_stream"
destination = Path(sys.argv[1])
destination.mkdir(parents=True, exist_ok=True)


def component(source, fixture, aliases=(), shared_headers=()):
    text = (work/source).read_text()
    text = text.replace('#include "rk2118_decoder_conv_fixture.h"', (work/fixture).read_text())
    for include in shared_headers:
        text = text.replace(f'#include "{include}"', "")
    prefix = "".join(f"#define {name} {alias}\n" for name, alias in aliases)
    suffix = "".join(f"#undef {name}\n" for name, _ in aliases)
    return prefix + text + "\n" + suffix


encoder = component(
    "rk2118_encoder_full_timing.c", "rk2118_full_stream_encoder_plan.h",
    tuple((name, "encoder_"+name) for name in ("tasks","descriptors","STAGING_BYTES","WAITING","READY")),
)
enhance = component("rk2118_inter_step.c", "rk2118_inter_step_fixture.h")
decoder = component(
    "rk2118_full_decoder_last_gate_tiles.c", "rk2118_decoder_biasfold_plan.h",
    tuple((name, "decoder_"+name) for name in ("project","ROWS","LUT_WORDS","bus","compact_packets")),
    ("rk2118_full_luts.h","rk2118_tanh_registers.h"),
)
loader = (work/"rk2118_stream_lz4.inc").read_text()
loader = re.sub(r"\bmodel\b", "stream_data", loader).replace("decompress_model", "stream_decompress")
main = (work/"rk2118_full_stream_main.inc").read_text()
pack_header = (work/"rk2118_full_stream_pack.h").read_text()
main = main.replace('#include "rk2118_full_stream_pack.h"', pack_header)
main = main.replace("static uint32_t stream_cycles", loader + "\nstatic uint32_t stream_cycles")
profile = "#define RK2118_WIDE_1X1 1\n" if "#define RK2118_WIDE_1X1 1" in pack_header else ""
(destination/"rk2118_full_stream.c").write_text("#define RK2118_FULL_STREAM 1\n"+profile+encoder+enhance+decoder+main)
