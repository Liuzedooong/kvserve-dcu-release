#!/usr/bin/env python3
"""Run a single KVServe scenario, or explicitly select a matched comparison."""
import sys

import compare
import engine


def requests_tp8(argv):
    return any(
        arg in ('--tp=8', '--pd-tp=8')
        or (arg in ('--tp', '--pd-tp') and argv[i+1:i+2] == ['8'])
        for i, arg in enumerate(argv)
    )


def store_comparison_requested(args):
    if args[:1] not in (['ssd_l3'], ['hbm_cpu_offload']):
        return False
    flags = args[1:]
    return any(flag in ('-h', '--help', '--group', '--order', '--tp=4')
               or flag.startswith(('--group=', '--order='))
               or (flag == '--tp' and flags[index+1:index+2] == ['4'])
               for index, flag in enumerate(flags))


def main():
    args = sys.argv[1:]
    if '--compare' in args or requests_tp8(args[1:]) or store_comparison_requested(args):
        return compare.main([arg for arg in args if arg != '--compare'])
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print("Add --compare to select the matched RAW / KVServe workload.")
    args = engine.parse()
    if args.arm == "raw":
        return compare.legacy_raw_pd(args)
    return engine.main(args)


if __name__ == "__main__":
    main()
