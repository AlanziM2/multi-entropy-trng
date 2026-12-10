#!/usr/bin/env bash
# Run NIST SP 800-90B ea_non_iid (1 bit per sample) on the named data files, in parallel.
# Usage: bash nist_run.sh name1 name2 ...   (names without .bin)
cd ~/trng_final
mkdir -p nist
EA=~/trng/SP800-90B_EntropyAssessment/cpp/ea_non_iid
one() {
  name=$1
  start=$(date +%s)
  echo "start $(date '+%H:%M:%S')" > "nist/$name.txt"
  "$EA" -v "data/$name.bin" 1 >> "nist/$name.txt" 2>&1
  status=$?
  end=$(date +%s)
  echo "exit status: $status   runtime seconds: $((end - start))" >> "nist/$name.txt"
  echo "$(date '+%H:%M:%S') NIST $name done, exit $status, $((end - start)) s" >> session_log.txt
}
for n in "$@"; do one "$n" & done
wait
for n in "$@"; do
  echo "===== $n"
  grep -i -e 'min(' -e 'h_original' -e 'h_bitstring' -e 'runtime' "nist/$n.txt"
done
