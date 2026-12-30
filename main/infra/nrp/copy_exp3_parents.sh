#!/bin/bash
# Steps 1 and 2 of copying the 12 stage-1 Exp2 parents from Delta to NRP; the Job
# "exp3_pilot3.py copy" is step 3. Reads the Exp2 results, never changes them.
#
#   bash copy_exp3_parents.sh list EXP2_RESULTS LIST_DIR        (on Delta: hashes about 34 GB)
#   bash copy_exp3_parents.sh send EXP2_RESULTS LIST_DIR DELTA_COLLECTION NRP_COLLECTION DEST_PATH
#
# "send" needs a logged-in Globus CLI and starts a transfer: only with the owner's approval.
# DEST_PATH is the exp3-pilot3-exp2 folder of the staging volume as the NRP collection sees it.
# EXP2_RESULTS and LIST_DIR are absolute paths.
# Pilot 4: "list" with HELDOUT=1, and ENVIRONMENTS="myo-key-turn" for other parents.
set -euo pipefail
[[ $# -ge 3 ]] || { sed -n '2,12p' "$0" >&2; exit 2; }
step=$1 exp2=$2 lists=$3

files() {
    for environment in ${ENVIRONMENTS:-dog-run humanoid-run}; do for seed in 3 4 5; do for size in small large; do
        run=${environment}_seed${seed}_reference_${size}
        # What the loader reads: the finished marker, the identity, the state named by
        # LATEST and the last diagnostic. All of the state is hashed into each result.
        state=$run/state/$(tr -d '[:space:]' < "$run/state/LATEST")
        ls "$run/analysis.json" "$run/official_protocol.json" "$run/state/LATEST" \
            "$run/official/raw_01000000/metrics.json" "$state/online_exp2_manifest.json"
        find "$state" -type f ! -name online_exp2_manifest.json
        # Pilot 4 stages b and c also read the held-out trajectory.
        if [[ ${HELDOUT:-} ]]; then ls "$run/official/raw_01000000/heldout.npz"; fi
    done; done; done
}

case $step in
list)
    mkdir -p "$lists"
    cd "$exp2"
    files | tr '\n' '\0' | xargs -0 -n 1 -P 4 sha256sum | sort -k2 > "$lists/parents.partial"
    mv "$lists/parents.partial" "$lists/parents.sha256"
    echo "$(wc -l < "$lists/parents.sha256") files listed in $lists/parents.sha256"
    ;;
send)
    from=$4 to=$5 destination=$6
    # The list itself goes along; the copy Job checks every file against it.
    { cut -c67- "$lists/parents.sha256" | while IFS= read -r file; do
          printf '"%s" "%s"\n' "$exp2/$file" "$destination/$file"
      done
      printf '"%s" "%s"\n' "$lists/parents.sha256" "$destination/parents.sha256"
    } | globus transfer "$from" "$to" --batch - --verify-checksum --label exp3-pilot3-parents
    ;;
*) echo "unknown step $step" >&2; exit 2 ;;
esac
