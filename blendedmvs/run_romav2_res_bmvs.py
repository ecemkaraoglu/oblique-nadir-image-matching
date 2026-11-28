import argparse
import sys
from pathlib import Path

_here = str(Path(__file__).resolve().parent)
if _here not in sys.path:
    sys.path.insert(0, _here)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--lr", type=int, required=True)
    ap.add_argument("--hr", type=int, required=True)
    ours, rest = ap.parse_known_args()
    hr = ours.hr if ours.hr > 0 else None

    import vismatch
    original_get_matcher = vismatch.get_matcher

    def patched_get_matcher(name, *args, **kwargs):
        matcher = original_get_matcher(name, *args, **kwargs)
        if name == "romav2":
            model = matcher.romav2_model
            model.H_lr = model.W_lr = ours.lr
            model.H_hr = model.W_hr = hr
            dtype = next(model.parameters()).dtype
            print(f"\n  [romav2 override] H_lr=W_lr={model.H_lr}  "
                  f"H_hr=W_hr={model.H_hr}  dtype={dtype}")
        return matcher

    vismatch.get_matcher = patched_get_matcher

    import run_matchers_auc_bmvs
    sys.argv = [run_matchers_auc_bmvs.__file__] + rest
    return run_matchers_auc_bmvs.main()


if __name__ == "__main__":
    sys.exit(main())
