#!/bin/bash
# Apply the working-tree patches to the freshly-cloned submodules.
#
#   git clone --recurse-submodules <repo> && bash third_party/patches/apply.sh
#
# The submodules pin the official upstream commits untouched; these are the
# one-hunk changes the paper describes (Appendix, protocol section), applied in
# the working tree rather than on forks so the provenance stays inspectable:
#
#   slimllm_fractional_bits.patch        SliM-LLM: accept fractional average
#                                        bit targets + export a fake-quant
#                                        state_dict for our shared harness
#   amq_restore_result_file_arg.patch    AMQ: restore the --result_file arg
#   amq_llama3_config_missing_keys.patch AMQ: complete the llama config keys
#                                        Llama-3 needs
#   llmawq_qwen3_lowbit.patch            llm-awq: low-bit (2/3-bit) Qwen3
#                                        support for the §5 AWQ contrast
#
# Idempotent: a patch that is already applied is skipped.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TP=$(dirname "$HERE")

apply() {  # <submodule dir> <patch...>
  local sub=$1; shift
  if [ -z "$(ls -A "$TP/$sub" 2>/dev/null)" ]; then
    echo "skip  $sub (not checked out — see third_party/VERSIONS)"
    return 0
  fi
  for p in "$@"; do
    if git -C "$TP/$sub" apply --reverse --check "$HERE/$p" 2>/dev/null; then
      echo "skip  $sub <- $p (already applied)"
    elif git -C "$TP/$sub" apply --check "$HERE/$p" 2>/dev/null; then
      git -C "$TP/$sub" apply "$HERE/$p" && echo "apply $sub <- $p"
    else
      echo "FAIL  $sub <- $p (does not apply cleanly)"; return 1
    fi
  done
}

rc=0
apply SliM-LLM slimllm_fractional_bits.patch || rc=1
apply AMQ amq_restore_result_file_arg.patch amq_llama3_config_missing_keys.patch || rc=1
apply llm-awq llmawq_qwen3_lowbit.patch || rc=1
exit $rc
