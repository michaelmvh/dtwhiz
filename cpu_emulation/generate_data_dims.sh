#!/bin/bash
# Writes the data_dims.hpp of one test shape to standard output.
#
# The header's text is not repeated here: it is taken from the here-document
# in build/build_DTWax_v2.sh, the script that generates the header for real
# builds, so the emulated kernel is compiled with exactly the derived constants
# (NUM_WAVES and so on) that a GPU build of the same shape would get. If that
# script is ever restructured so that this extraction stops working, this
# script fails loudly and needs updating.
#
# Usage: generate_data_dims.sh <build script> <segment size> <query batch size> <ref len> <query len> <num reads>
set -euo pipefail

if [ $# -ne 6 ]; then
  echo "Usage: $0 <build script> <segment size> <query batch size> <ref len> <query len> <num reads>" >&2
  exit 1
fi

build_script=$1
# These are the variable names the here-document in the build script refers to.
segment_size=$2
query_batch_size=$3
ref_len=$4
query_len=$5
num_reads=$6
script_path="$build_script (text extracted by cpu_emulation/generate_data_dims.sh)"
export segment_size query_batch_size ref_len query_len num_reads script_path

# The lines strictly between `cat <<EOL > "$output_file"` and the closing `EOL`.
header_template=$(sed -n '/^cat <<EOL/,/^EOL$/p' "$build_script" | sed '1d;$d')
if [ -z "$header_template" ]; then
  echo "Error: found no 'cat <<EOL ... EOL' here-document in $build_script" >&2
  exit 1
fi

# Expand the shell variables in the template exactly as the build script's own
# here-document would. `set -u` turns a variable this script does not know
# about into an error.
header=$(eval "cat <<END_OF_EXTRACTED_TEMPLATE
$header_template
END_OF_EXTRACTED_TEMPLATE")

for required_macro in WARP_SIZE QUERY_BATCH_SIZE SEGMENT_SIZE REF_LEN QUERY_LEN NUM_READS \
                      REF_TILE_SIZE REF_BATCH QUERY_BATCH NUM_WAVES; do
  if ! grep -q "^#define $required_macro " <<<"$header"; then
    echo "Error: the header extracted from $build_script does not define $required_macro" >&2
    exit 1
  fi
done

printf '%s\n' "$header"
