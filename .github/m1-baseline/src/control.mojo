from std.sys import argv
from final_driver import checked_identity
from public_mixed import run


def main() raises:
    var identity = checked_identity()
    if String(argv()[1]) == "identity":
        print(identity)
    else:
        run()
