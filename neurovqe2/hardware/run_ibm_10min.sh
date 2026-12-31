#!/bin/bash
# IBM Quantum 10-Minute Layout Validation - Quick Runner
# Usage: ./run_ibm_10min.sh prepare|execute|analyze [args]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

PYTHON="python3"
MODULE="neurovqe2.hardware.ibm_10min_experiment"

show_usage() {
    echo "IBM Quantum 10-Minute Layout Validation"
    echo "Usage: $0 {prepare|execute|analyze} [options]"
    echo ""
    echo "Commands:"
    echo "  prepare  --molecule LiH --backend ibm_brisbane    # Prepare circuits locally"
    echo "  execute  --prep-dir ibm_prep/... --backend ibm_brisbane  # Run during 10-min window"
    echo "  analyze  --results-dir ibm_results/...                  # Analyze results"
    echo ""
    echo "Example workflow:"
    echo "  1. $0 prepare --molecule LiH --backend ibm_brisbane"
    echo "  2. # During your 10-min IBM slot:"
    echo "  $0 execute --prep-dir ibm_prep/20241231_120000 --backend ibm_brisbane"
    echo "  3. $0 analyze --results-dir ibm_results/20241231_120500"
}

case "${1:-}" in
    prepare)
        shift
        $PYTHON -m $MODULE prepare "$@"
        ;;
    execute)
        shift
        $PYTHON -m $MODULE execute "$@"
        ;;
    analyze)
        shift
        $PYTHON -m $MODULE analyze "$@"
        ;;
    *)
        show_usage
        exit 1
        ;;
esac